"""Explicit CPU acceptance injection for the configured CLI (not on its default path).

ARENA_OLD restores the empty-queue gate for an A/B; ARENA_STEP_SCORE gives
Dummy a different confidence at each step. Without ARENA_TRACE no hook runs.
"""
import functools, importlib.machinery, json, os, sys, time
log = os.getenv("ARENA_TRACE")
targets = {
    "astrolabe.design.branching": ("BranchingPolicy", "admit"),
    "astrolabe.evaluators.dummy": ("DummyEvaluator", "run_function"),
    "astrolabe.design.store": ("DataStore", "_persist_references"),
    "astrolabe.design.native_refinement": ("DurableNativeRefinementOwner", "_propose_continuation"),
    "astrolabe.design.refinement_worker": ("_Worker", "execute"),
    "astrolabe.design.runtime": ("Runtime", "save"),
}
def record(kind, **fields):
    fd = os.open(log, os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o600)
    try: os.write(fd, (json.dumps(dict(kind=kind,t=time.monotonic(),pid=os.getpid(),**fields))+"\n").encode())
    finally: os.close(fd)
def instrument(module):
    clsname, method = targets[module.__name__]
    cls = getattr(module, clsname)
    fn = getattr(cls, method)
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        if method == "admit":
            state, action = args
            if action.jobs:
                record(action.jobs[0].phase, gen=state.generation, ids=[x.id for x in action.jobs], queued=len(state.queued), pending=len(state.pending))
        if method == "_propose_continuation":
            dur=float(os.getenv("ARENA_PROPOSE", "0"))
            if args[0].job.id % 6 == 1: dur+=float(os.getenv("ARENA_BATCH_DELAY","0"))
            if dur:
                def delayed():
                    from astrolabe.design.continuation import TransportWait
                    def wait():
                        record("proposal_work",id=args[0].job.id); time.sleep(dur)
                    yield TransportWait(wait)
                    return (yield from fn(self,*args,**kwargs))
                return delayed()
        if method == "run_function":
            record("infer_start")
            time.sleep(float(os.getenv("ARENA_INFER", "0")))
            if os.getenv("ARENA_DAEMON"):
                from astrolabe.runtime.model_daemon import OwnedModelDaemon, DaemonSpec
                owner=OwnedModelDaemon(DaemonSpec("cpu-acceptance", "cpu_model:load", {},
                    env={"PYTHONPATH": os.environ["PYTHONPATH"]}), startup_timeout=25, shutdown_timeout=5)
                try: owner.request({"operation":"infer"})
                finally: owner.shutdown()
            if os.getenv("ARENA_FAIL"): raise RuntimeError("CPU evaluator injected failure")
        if method == "execute": record("worker_start",id=args[0]["id"])
        start=time.monotonic()
        ret=fn(self,*args,**kwargs)
        if method in ("run_function", "_persist_references","execute"):
            record(method+"_end",duration=time.monotonic()-start)
        if method=="save" and args[0]=="control/state" and args[1].request is None:
            if args[1].state.codec.endswith("BranchingState/v1"):
                state=self.data.get(args[1].state)
            else:
                from astrolabe.design.branch_checkpoint import BranchCheckpointStore
                state=BranchCheckpointStore(self.data).get(args[1].state,None)
            from astrolabe.runtime.model_execution import capture_random_state
            import random, numpy
            record("frontier", rng=capture_random_state(), evaluated=len(state.records), proposals=state.proposals,
                   python_rng=random.getstate(), numpy_rng=numpy.random.get_state()[1].tolist(),
                   numpy_pos=numpy.random.get_state()[2])
            if os.getenv("ARENA_CUT") and len(state.records)>=8 and not (state.pending or state.queued or state.batch):
                record("cut",evaluated=len(state.records)); raise KeyboardInterrupt("accepted frontier cut")
        return ret
    setattr(cls,method,run)
    if method=="_persist_references":
        original_event=module.event
        def observed(name,**fields):
            if name=="datastore.persist.reuse": record("reuse",**fields)
            return original_event(name,**fields)
        module.event=observed
    if method=="run_function" and os.getenv("ARENA_STEP_SCORE"):
        original_output=cls.prepare_output
        @functools.wraps(original_output)
        def scored(self, output, inputs, runtime_config):
            from astrolabe.core.runtime_context import resolve_runtime_context
            self._plddt=0.25+0.02*resolve_runtime_context().current_run_state.step
            return original_output(self,output,inputs,runtime_config)
        cls.prepare_output=scored
    if method=="admit" and os.getenv("ARENA_OLD"):
        current=cls._can_issue_proposals
        cls._can_issue_proposals=lambda self,state: current(self,state) and (not self.pipeline or not state.queued)
class Monitor:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in targets: return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if not spec: return None
        original=spec.loader.exec_module
        def execute(module):
            original(module); instrument(module)
        spec.loader.exec_module=execute
        return spec
if log: sys.meta_path.insert(0,Monitor())
