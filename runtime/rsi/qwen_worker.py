"""Local inference process. The science environment never imports GPU dependencies."""
import json
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def send(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def main():
    weights = Path(sys.argv[1])
    record = json.loads((weights / 'verified.json').read_text())
    if record['repo'] != 'Qwen/Qwen3-8B' or record['dtype'] != 'bfloat16':
        raise ValueError('Expected verified Qwen3-8B BF16 weights')
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 21 * 1024**3:
        raise RuntimeError('Select a single GPU with at least 21 GiB available')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The selected GPU does not support BF16')
    config = AutoConfig.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    # Use Qwen3's native context as the YaRN base, not the checkpoint's 40960 position limit.
    yarn = dict(rope_type='yarn', factor=2.0, original_max_position_embeddings=32768)
    config.max_position_embeddings = int(yarn['original_max_position_embeddings'] * yarn['factor'])
    if hasattr(config, 'rope_parameters'):
        # Transformers 5 stores the checkpoint's rope_theta in rope_parameters.
        config.rope_parameters = {**(config.rope_parameters or {}), **yarn}
    else:
        config.rope_scaling = yarn
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    tokenizer.model_max_length = config.max_position_embeddings
    model = AutoModelForCausalLM.from_pretrained(
        weights, config=config, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation='sdpa',
    ).to('cuda:0').eval()
    if model.config.model_type != 'qwen3' or any(t.dtype != torch.bfloat16 for t in model.parameters()):
        raise RuntimeError('Unexpected local model architecture or dtype')
    window = model.config.max_position_embeddings
    send(dict(model=record['repo'], revision=record['revision'], dtype='bfloat16',
              context_window=window, rope_scaling=yarn, gpu=torch.cuda.get_device_name(0),
              allocated_bytes=torch.cuda.memory_allocated(0)))
    for line in sys.stdin:
        request = json.loads(line)
        prompt = tokenizer.apply_chat_template(request['messages'], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
        count = inputs.input_ids.shape[-1]
        limit = min(request['max_tokens'], window - count)
        if limit <= 0:
            send(dict(error='context_length_exceeded', prompt_tokens=count))
            continue
        try:
            with torch.inference_mode():
                output = model.generate(**inputs.to('cuda:0'), do_sample=False,
                                        max_new_tokens=limit, pad_token_id=tokenizer.eos_token_id)
            tokens = output[0, count:].tolist()
            del output
        except torch.cuda.OutOfMemoryError:
            # Leave the exception scope before clearing the cache. Its traceback
            # can retain tensors from the failed generation.
            tokens = None
        finally:
            del inputs
        if tokens is None:
            torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info()
            send(dict(error='cuda_out_of_memory', prompt_tokens=count, max_new_tokens=limit,
                      free_bytes=free_bytes, allocated_bytes=torch.cuda.memory_allocated(0)))
            continue
        eos = model.generation_config.eos_token_id
        stop_ids = eos if isinstance(eos, list) else [eos]
        reason = 'stop' if tokens[-1] in stop_ids else 'length'
        send(dict(choices=[dict(message=dict(role='assistant', content=tokenizer.decode(
                      tokens, skip_special_tokens=True)), finish_reason=reason)],
                  usage=dict(prompt_tokens=count, completion_tokens=len(tokens))))


if __name__ == '__main__':
    main()
