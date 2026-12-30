"""Role-scoped tools shared by the active evidence protocols."""

def tools(role, protocol=None):
    ids = {'sample_ids': {'type':'array','items':{'type':'string'}},
           'sample_ids_file': {'type':'string','description':'Workspace-relative UTF-8 file, one sample ID per line.'}}
    shared = [
        {'name':'annotation_status','description':'Read current shared annotation budget and dataset/validation membership. No labels are charged.',
         'input_schema':{'type':'object','properties':{},'required':[]}},
        {'name':'fetch_data',
         'description':'Preview up to ten permitted samples. Each shows label_available and, for acquired '
                       'spectra, label_array_lengths. Inputs are included when space permits. '
                       'record_count and next_offset refer to the full page. '
                       'Use offset and limit (1..4096), pages=1. For bulk analysis, read '
                       'problem_path/data/samples.sqlite in code. For exact page data, use read_tool_result '
                       'with the call_id.',
         'input_schema':{'type':'object','properties':{**ids,
             'split':{'type':'string','enum':['train','val','pool','labeled','D0','Q','V','all']},
             'offset':{'type':'integer'},'limit':{'type':'integer'},'pages':{'type':'integer'}},'required':[]}},
    ]
    if role == 'meta':
        for name, purpose in [('select_final_artifact', 'Record or replace your choice of an existing model during the read-only review after research closes.'),
                              ('finish_experiment', 'Select an existing model and end the read-only final review. Research has already closed; no successor is published.')]:
            shared.append({'name': name, 'description': purpose +
                ' Compare historical trajectories, verified validation scores and validation cohort hashes yourself. '
                'Choose an eligible artifact ID and explain the comparison. The host does not choose the highest score. '
                'No Test feedback is available. Only a completed verified artifact can be selected.',
                'input_schema': {'type': 'object', 'properties': {
                    'artifact': {'type': 'string'}, 'reason': {'type': 'string'}},
                    'required': ['artifact', 'reason']}})
        shared.append({'name':'query_labels','description':'Acquire exact Q sample IDs against the shared annotation budget. Each new unique record is charged once. Acquired labels enter training until explicitly selected for validation. Explain the evidence gap and selection rationale.',
          'input_schema':{'type':'object','properties':{**ids,'reason':{'type':'string'}},'required':['reason']}})
    else:
        shared += [
            {'name':'select_validation','description':'Register the exact acquired sample IDs to use for internal validation where official V is absent. Each call replaces the selection; [] clears it. Choose your own splitting tools and revise the selection during research. The host checks sample ID and group ID disjointness before fitting. Official V stays unchanged. Read current roles through the public data interface. Pass sample_ids or a workspace sample_ids_file.',
             'input_schema':{'type':'object','properties':ids,'required':[]}},
            {'name':'request_labels','description':'Request additional data/labels by proposing sample IDs or an information gap to Meta. An accepted request immediately ends this Task stage and starts the next Meta stage within the shared research budget, even without an evaluated baseline. Save useful files and notes before calling. Meta decides whether, what, how many and when to annotate; this request itself charges no labels. Invalid requests return an error without handing off.',
             'input_schema':{'type':'object','properties':{**ids,'criteria':{'type':'string'},'count':{'type':'integer'},'reason':{'type':'string'}},'required':['reason']}},
        ]
    return shared
