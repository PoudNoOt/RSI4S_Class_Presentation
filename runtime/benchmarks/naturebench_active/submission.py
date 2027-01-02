"""Eligibility checks shared by Meta and host selection."""
from pathlib import Path

from rsi.common import digest
from rsi.evaluation import valid_score
from benchmarks.naturebench_active.common import sha256


def selection_candidates(task, runs, primary):
    artifacts={a['id']:a for run in runs for a in run.get('artifacts',[])}
    eligible={};candidates=[];excluded=[];cohorts={}
    for run in runs:
        for feedback in run.get('evaluations',[]):
            identity=feedback.get('artifact');artifact=artifacts.get(identity)
            reason=None
            if artifact is None or feedback.get('error') or not valid_score(feedback,primary):
                reason='No successful finite validation score'
            elif feedback.get('inference_verification',{}).get('source_files_sha256')!=digest(artifact['files']):
                reason='Missing matching host inference proof'
            elif (feedback.get('training_audit',{}).get('status') != 'passed' or
                  any(feedback['training_audit'].get(k) != 0 for k in ('sample_id_overlap', 'group_id_overlap'))):
                reason='Missing isolated host fitting proof'
            else:
                model=Path(feedback['fitted_artifact']['path'])
                expected=feedback['fitted_artifact']['files']
                try:
                    actual = {p.name: sha256(p) for p in model.iterdir()}
                except OSError:
                    actual = None
                if actual != expected:
                    reason='Validated fitted artifact changed'
                elif expected['model.py']!=artifact['files'].get('model.py'):
                    reason='Fitted program differs from the submitted program'
            if reason:
                excluded.append(dict(artifact=identity,reason=reason));continue
            eligible[identity]=artifact
            cohort=feedback['validation_cohort'];cohorts[cohort['sha256']]=cohort
            candidates.append(dict(artifact=identity,raw_scores=feedback['raw_scores'],validation_cohort=cohort,
                validation_coverage=feedback.get('validation_coverage'),
                aggregate_improvement=feedback['aggregate_improvement'],
                aggregate_scope=feedback.get('aggregate_scope','Development validation on a fixed unit scale, not relative to any published value; not a Test improvement')))
    report=dict(policy='verified_selection_with_host_fallback',eligible=len(eligible),artifacts=len(artifacts),candidates=candidates,
                excluded=excluded,validation_cohorts=list(cohorts.values()),same_validation_membership=len(cohorts)==1,
                automatic_scalar_ranking=False,
                test_used_for_selection=False)
    return eligible,report


def select_submission(task, runs, primary, decision):
    from benchmarks.selection import select
    eligible, report = selection_candidates(task, runs, primary)
    report['automatic_scalar_ranking'] = isinstance(decision, dict) and decision.get('source') == 'host_fallback'
    return select(eligible, report, decision)
