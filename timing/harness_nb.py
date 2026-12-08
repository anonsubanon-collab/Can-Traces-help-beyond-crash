import ast, contextlib as _ctx, io as _io, json, os, random, re, subprocess as _sp, sys
import pwd as _pwd
import signal as _sig
import ast as _ast_l, json as _json_l, tempfile as _tf_l, shutil as _sh_l, subprocess as _sp_l, sys as _sys_l

os.environ.setdefault("ICTEVAL_BCB_PY", os.environ.get("ICTEVAL_HOME", os.path.expanduser("~")) + "/venv_bcb/bin/python")
TRACE_LCB_LINES = True

COVERAGE_FRACS = [0.25, 0.50, 0.75]

MAX_IO_TESTS = 100

TRACE_MODE = 'cf_state'

_PRIM = (int, float, bool, str, type(None))

def _safe_repr(v, maxlen=40):
    try:
        if isinstance(v, bool):  return f"bool:{int(v)}"
        if isinstance(v, int):    return f"int:{v}"
        if isinstance(v, float): return f"float:{round(v,4)}"
        if isinstance(v, str):
            sv = v if len(v) <= maxlen else v[:maxlen] + '~'
            return f"str:{sv!r}:len{len(v)}"
        if isinstance(v, (list, tuple, set)):
            head = list(v)[:6]
            hv = ','.join(_safe_repr(x, 12) for x in head)
            return f"{type(v).__name__}:len{len(v)}:[{hv}]"
        if isinstance(v, dict):
            ks = list(v.keys())[:5]
            return f"dict:len{len(v)}:keys={ks}"
        if v is None: return "None"
        return f"{type(v).__name__}"
    except Exception:
        return "unrepr"

def _concrete_val(v):
    return _safe_repr(v, 24)

def _strip_assert_to_call(assertion, entry_point):
    try:
        a = assertion.strip()
        if a.startswith('assert '): a = a[len('assert '):]
        tree = ast.parse(a, mode='eval')
        node = tree.body
        _names = {'candidate'} | ({entry_point} if entry_point else set())
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _names:
                return ast.unparse(n)
        return None
    except Exception:
        return None
    return None

class _ExecTimeout(BaseException):
    pass

def _on_alarm(signum, frame):
    raise _ExecTimeout()

@_ctx.contextmanager
def _time_limit(sec):
    old = _sig.signal(_sig.SIGALRM, _on_alarm)
    _sig.setitimer(_sig.ITIMER_REAL, float(sec), 0.5)
    try:
        yield
    finally:
        _sig.setitimer(_sig.ITIMER_REAL, 0)
        _sig.signal(_sig.SIGALRM, old)

TIMEOUT_COUNTS = {'trace_calls': 0, 'label_asserts': 0, 'module_exec': 0}

_SAFE_MEMO, _LCB_MEMO, _PLAIN_MEMO, _EXPOSED_MEMO = {}, {}, {}, {}

def _memo_put(d, k, v):
    if len(d) > 200000: d.clear()
    d[k] = v
    return v

def collect_trace_safe(sol, assertions, entry_point, timeout=5):
    _k = (sol, tuple(assertions), entry_point, timeout)
    if _k in _SAFE_MEMO: return _SAFE_MEMO[_k]
    return _memo_put(_SAFE_MEMO, _k, _collect_trace_safe_impl(sol, assertions, entry_point, timeout))

def _collect_trace_safe_impl(sol, assertions, entry_point, timeout=5):
    events = []
    def _t(frame, event, arg):
        if frame.f_code.co_filename != '<s>': return None
        if len(events) >= 300: sys.settrace(None); raise RuntimeError()
        fn = frame.f_code.co_name; ln = frame.f_lineno; locs = frame.f_locals
        if event == 'call':
            events.append(f"CALL:{fn}:args={','.join(list(locs.keys())[:6])}")
        elif event == 'line':
            if TRACE_MODE == 'cf_state':
                ts = ','.join(f"{k}={_concrete_val(v)}" for k,v in locs.items()
                             if isinstance(v, _PRIM) and not k.startswith('_'))[:160]
            else:
                ts = ','.join(k for k,v in locs.items()
                             if isinstance(v, _PRIM) and not k.startswith('_'))[:80]
            events.append(f"LINE:{fn}:L{ln}:{ts}")
        elif event == 'return':
            events.append(f"RET:{fn}:{_safe_repr(arg)}")
        elif event == 'exception':
            events.append(f"EXC:{fn}:L{ln}:{arg[0].__name__ if arg and arg[0] else 'unk'}")
        return _t

    calls = [c for c in (_strip_assert_to_call(a, entry_point) for a in assertions) if c]
    ns_tr = {}
    try:
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf), _ctx.redirect_stderr(buf):
            try:
                with _time_limit(timeout): exec(compile(sol, '<s>', 'exec'), ns_tr)
            except _ExecTimeout:
                TIMEOUT_COUNTS['module_exec'] += 1; events.append("CALLEXC:TimeoutError"); raise
            if entry_point and entry_point in ns_tr: ns_tr['candidate'] = ns_tr[entry_point]
            for ci, c in enumerate(calls):
                runner = (f'def _run{ci}():\n    {c}\n_run{ci}()')
                try:
                    with _time_limit(timeout):
                        sys.settrace(_t)
                        try:
                            exec(compile(runner, '<run>', 'exec'), ns_tr)
                        finally:
                            sys.settrace(None)
                except _ExecTimeout:
                    sys.settrace(None); TIMEOUT_COUNTS['trace_calls'] += 1
                    events.append("CALLEXC:TimeoutError")
                except (Exception, SystemExit) as _ex:
                    events.append(f"CALLEXC:{type(_ex).__name__}")
                finally:
                    sys.settrace(None)
    except (Exception, _ExecTimeout, SystemExit):
        sys.settrace(None)
    trace = ('\n'.join(events[:300]) if events
             else ('no_calls' if not calls else 'no_events'))

    passed = False
    try:
        ns_lab = {}
        buf2 = _io.StringIO()
        with _ctx.redirect_stdout(buf2), _ctx.redirect_stderr(buf2):
            with _time_limit(timeout): exec(compile(sol, '<s>', 'exec'), ns_lab)
            if entry_point and entry_point in ns_lab: ns_lab['candidate'] = ns_lab[entry_point]
            for _ai, a in enumerate(assertions):
                h = f'def _check{_ai}():\n    {a}\n_check{_ai}()'
                try:
                    with _time_limit(timeout): exec(compile(h, '<t>', 'exec'), ns_lab)
                except _ExecTimeout:
                    TIMEOUT_COUNTS['label_asserts'] += 1; raise
        passed = True
    except (Exception, _ExecTimeout, SystemExit):
        passed = False
    return trace, passed

def build_full_solution(prob, code_body):
    prompt = prob.get('prompt', ''); code = code_body.strip()
    if not prompt: return code
    if code.startswith(prompt.rstrip()): return code
    try:
        tree = ast.parse(code)
        if tree.body and isinstance(tree.body[0], ast.FunctionDef):
            return prompt + code
    except: pass
    return prompt + code

def _bcb_fix_body(body):
    out=[]
    for ln in body.split('\n'):
        if ln.strip()=='' : out.append(ln)
        elif not ln.startswith((' ','\t')): out.append('    '+ln)
        else: out.append(ln)
    return '\n'.join(out)

def _bcb_sandbox_ids():
    try:
        u = _pwd.getpwnam(os.environ.get('ICTEVAL_BCB_SANDBOX_USER', 'bcbsandbox')); return u.pw_uid, u.pw_gid
    except KeyError:
        return None

_BCB_SB = _bcb_sandbox_ids()

BCB_SANDBOX = os.environ.get('ICTEVAL_BCB_SANDBOX_USER', 'bcbsandbox') if _BCB_SB else None

def _sandbox_kw(cwd):
    if _BCB_SB is None:
        _env = {k: v for k, v in os.environ.items() if not (k.endswith('_API_KEY') or k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'))}
        _env.update(HOME=cwd, TMPDIR=cwd, MPLCONFIGDIR=cwd, XDG_CACHE_HOME=cwd,
                    MPLBACKEND='Agg')
        _nl = os.environ.get('NLTK_DATA') or os.path.expanduser('~/nltk_data')
        if os.path.isdir(_nl): _env['NLTK_DATA'] = _nl
        return dict(env=_env)
    for _root, _dirs, _files in os.walk(cwd):
        os.chown(_root, *_BCB_SB)
        for _f in _files: os.chown(os.path.join(_root, _f), *_BCB_SB)
    env = {k: v for k, v in os.environ.items() if not (k.endswith('_API_KEY') or k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'))}
    env.update(HOME=cwd, TMPDIR=cwd, MPLCONFIGDIR=cwd, XDG_CACHE_HOME=cwd, MPLBACKEND='Agg')
    _nltk = os.environ.get('NLTK_DATA') or os.path.expanduser('~/nltk_data')
    if os.path.isdir(_nltk): env['NLTK_DATA'] = _nltk
    return dict(user=_BCB_SB[0], group=_BCB_SB[1], extra_groups=[], env=env)

_LCB_TRACER = r"""
import sys, io, contextlib
_SOL = open(sys.argv[1]).read(); _OUT = sys.argv[2]
_EV = []; _CAP = 300
_PRIM = (int, float, bool, str, type(None))
def _rep(v, n=24):
    try:
        if isinstance(v, bool): return f"bool:{int(v)}"
        if isinstance(v, int): return f"int:{v}"
        if isinstance(v, float): return f"float:{round(v,4)}"
        if isinstance(v, str): return f"str:{(v if len(v)<=n else v[:n]+'~')!r}:len{len(v)}"
        if isinstance(v, (list, tuple, set)): return f"{type(v).__name__}:len{len(v)}"
        if isinstance(v, dict): return f"dict:len{len(v)}"
        if v is None: return "None"
        return type(v).__name__
    except Exception: return "unrepr"
def _t(frame, event, arg):
    if frame.f_code.co_filename != '<sol>': return _t
    if len(_EV) >= _CAP: return None
    fn = frame.f_code.co_name; ln = frame.f_lineno; locs = frame.f_locals
    if event == 'call':
        _EV.append(f"CALL:{fn}:args={','.join(list(locs.keys())[:6])}")
    elif event == 'line':
        ts = ','.join(f"{k}={_rep(v)}" for k, v in locs.items()
                      if isinstance(v, _PRIM) and not k.startswith('_'))[:160]
        _EV.append(f"LINE:{fn}:L{ln}:{ts}")
    elif event == 'return':
        _EV.append(f"RET:{fn}:{_rep(arg)}")
    elif event == 'exception':
        _EV.append(f"EXC:{fn}:L{ln}:{arg[0].__name__ if arg and arg[0] else 'unk'}")
    return _t
out = io.StringIO(); err = 0
try:
    with contextlib.redirect_stdout(out):
        sys.settrace(_t)
        try: exec(compile(_SOL, '<sol>', 'exec'), {'__name__': '__main__'})
        finally: sys.settrace(None)
except SystemExit: pass
except Exception as e:
    _EV.append(f"EXC:<module>:{type(e).__name__}"); err = 1
open(_OUT, 'w').write('\n'.join(_EV) if _EV else 'no_events')
sys.stdout.write(out.getvalue()); sys.exit(err)
"""

def collect_trace_lcb_lines(solution_code, raw_tests, timeout=10):
    import tempfile
    passed_count = 0; lines = []
    _tests = raw_tests[:MAX_IO_TESTS]
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, 'sol.py'); rp = os.path.join(td, 'tracer.py'); op = os.path.join(td, 'trace.txt')
        open(sp, 'w').write(solution_code); open(rp, 'w').write(_LCB_TRACER)
        for inp_str, exp_str in _tests:
            _mk = (solution_code, inp_str, exp_str, timeout)
            if _mk in _LCB_MEMO:
                _ok, _ln = _LCB_MEMO[_mk]; passed_count += _ok; lines += _ln; continue
            _ok, _ln = 0, []
            try:
                if os.path.exists(op): os.remove(op)
                r = _sp.run([sys.executable, rp, sp, op], input=inp_str, capture_output=True, text=True, timeout=timeout, cwd=td)
                actual = r.stdout.strip(); expected = exp_str.strip()
                _ok = int(actual == expected)
                tr = open(op).read() if os.path.exists(op) else 'no_events'
                out_snip = (actual[:60] + '~') if len(actual) > 60 else actual
                _ln = [f"STDIN:len{min(len(inp_str),99)}", tr,
                       f"STDOUT:{out_snip!r}:len{min(len(actual),99)}", f"RUNERR:{int(r.returncode != 0)}"]
            except _sp.TimeoutExpired:
                _ln = ["ERROR:Timeout"]
            except Exception as ex:
                _ln = [f"ERROR:{type(ex).__name__}"]
            _memo_put(_LCB_MEMO, _mk, (_ok, _ln)); passed_count += _ok; lines += _ln
    passed = (len(_tests) > 0) and (passed_count == len(_tests))
    return ('\n'.join(lines) or 'empty_trace'), passed

def _lcb_decode_cases(raw):
    if not raw: return []
    try:
        cases=json.loads(raw)
        if isinstance(cases,str): cases=json.loads(cases)
        if isinstance(cases,list): return cases
    except: pass
    try:
        import base64, zlib
        dec=zlib.decompress(base64.b64decode(raw))
        cases=json.loads(dec)
        if isinstance(cases,str): cases=json.loads(cases)
        if isinstance(cases,list): return cases
    except: pass
    try:
        import base64, pickle, zlib
        cases=pickle.loads(zlib.decompress(base64.b64decode(raw)))
        if isinstance(cases,(bytes,bytearray)): cases=cases.decode()
        if isinstance(cases,str): cases=json.loads(cases)
        if isinstance(cases,list): return cases
    except: pass
    return []

def _lcb_parse_tests(prob):
    cases=[]; n_pub=0
    for fld in ('public_test_cases','private_test_cases'):
        dec=_lcb_decode_cases(prob.get(fld,''))
        if fld=='public_test_cases': n_pub=len(dec)
        cases += dec
    out=[]; kinds=set()
    for c in cases:
        if not isinstance(c,dict): continue
        i=c.get('input'); o=c.get('output'); kinds.add(c.get('testtype','stdin'))
        if i is not None and o is not None:
            out.append((i,o))
    prob['_n_public']=n_pub; prob['_testtypes']=sorted(kinds)
    return out

ICPC_LCB_TIMEOUT_S = 8

ICPC_BCB_EXPOSED_TIMEOUT_S = 120

def _icpc_killpg(p):
    import signal as _sig
    try: os.killpg(p.pid, _sig.SIGKILL)
    except (ProcessLookupError, PermissionError): pass
    try: p.wait(timeout=10)
    except Exception: pass

def _run_killpg(cmd, timeout, cwd=None, env=None, input=None, user=None, group=None, extra_groups=None, **_ignored):
    import subprocess as _s, tempfile as _t
    with _t.TemporaryFile() as fo, _t.TemporaryFile() as fe:
        kw = dict(cwd=cwd, env=env, stdout=fo, stderr=fe, start_new_session=True,
                  stdin=(_s.PIPE if input is not None else _s.DEVNULL))
        if user is not None: kw.update(user=user, group=group, extra_groups=extra_groups)
        p = _s.Popen(cmd, **kw)
        try:
            if input is not None: p.communicate(input=input.encode('utf-8', 'replace'), timeout=timeout)
            else: p.wait(timeout=timeout)
        except _s.TimeoutExpired:
            _icpc_killpg(p); raise _s.TimeoutExpired(cmd, timeout)
        finally:
            _icpc_killpg(p)
        fo.seek(0); fe.seek(0)
        return _s.CompletedProcess(cmd, p.returncode, fo.read().decode('utf-8', 'replace'), fe.read().decode('utf-8', 'replace'))

BCB_PY = os.environ.get('ICTEVAL_BCB_PY', _sys_l.executable)

_BCB_EXPOSED_RUNNER = """# icpc-bcb-split: runner for the EXPOSED half of a BigCodeBench unittest file.
# Executed as a subprocess:  python bcb_exposed_runner.py <sol.py> <test.py> <out.json> <mode> <exposed.json>
#   mode = 'crash' : untraced; reports exceptions that ESCAPE FROM SOLUTION FRAMES (crash detector input)
#          'trace' : sys.settrace on solution frames only; assertions neutralised so that pass/fail can't
#                    change which calls run (no verdict reaches the trace)
#          'pass'  : real assertions, exposed methods only (reference-using "exposed pass rate" executor row)
# The hidden half of the test methods is never executed here. The full-suite LABEL is computed elsewhere, untraced.
import sys, json, io, ast, contextlib, unittest, types

_SOL_P, _TEST_P, _OUT, _MODE, _EXP_P = sys.argv[1:6]
_SOL = open(_SOL_P).read(); _TEST = open(_TEST_P).read(); _EXPOSED = json.load(open(_EXP_P))
_CAP = 300
_PRIM = (int, float, bool, str, type(None))

def _rep(v, n=24):
    try:
        if isinstance(v, bool): return f"bool:{int(v)}"
        if isinstance(v, int): return f"int:{v}"
        if isinstance(v, float): return f"float:{round(v,4)}"
        if isinstance(v, str): return f"str:{(v if len(v)<=n else v[:n]+'~')!r}:len{len(v)}"
        if isinstance(v, (list, tuple, set)): return f"{type(v).__name__}:len{len(v)}"
        if isinstance(v, dict): return f"dict:len{len(v)}"
        if v is None: return "None"
        return type(v).__name__
    except Exception: return "unrepr"

_EV = []          # events of the CURRENT test method
def _t(frame, event, arg):
    # identical event format to the original BCB/HE+ tracers; solution frames only
    # Non-solution frames are never recorded, so they get no local tracer (the original tracers returned _t,
    # which traced every library line, e.g. 3.6M random.shuffle calls in BCB/0). Same events, much less overhead.
    if frame.f_code.co_filename != '<sol>': return None
    if len(_EV) >= _CAP:
        sys.settrace(None); return None          # cap reached: stop tracing this test method entirely
    fn = frame.f_code.co_name; ln = frame.f_lineno; locs = frame.f_locals
    if event == 'call':
        _EV.append(f"CALL:{fn}:args={','.join(list(locs.keys())[:6])}")
    elif event == 'line':
        ts = ','.join(f"{k}={_rep(v)}" for k, v in locs.items()
                      if isinstance(v, _PRIM) and not k.startswith('_'))[:160]
        _EV.append(f"LINE:{fn}:L{ln}:{ts}")
    elif event == 'return':
        _EV.append(f"RET:{fn}:{_rep(arg)}")
    elif event == 'exception':
        _EV.append(f"EXC:{fn}:L{ln}:{arg[0].__name__ if arg and arg[0] else 'unk'}")
    return _t

class _StripAsserts(ast.NodeTransformer):
    \"\"\"`assert X, msg`  ->  `X`  (the expression, which may call task_func, still runs; no verdict).\"\"\"
    def visit_Assert(self, node):
        return ast.copy_location(ast.Expr(value=node.test), node)

def _neutralise_assertions():
    TC = unittest.TestCase
    class _Expect:
        \"\"\"assertRaises/assertWarns stand-in: swallows the EXPECTED exception types only.\"\"\"
        def __init__(self, exc): self.exc = exc if isinstance(exc, tuple) else (exc,); self.exception = None
        def __enter__(self): return self
        def __exit__(self, et, ev, tb):
            if et is not None and issubclass(et, self.exc):
                self.exception = ev; return True
            return False                         # unexpected exception propagates (may be a crash)
    def _mk_expect(exc, *args, **kw):
        if args and callable(args[0]):
            with _Expect(exc): args[0](*args[1:], **kw)
            return None
        return _Expect(exc)
    def _expect_regex(exc, _regex, *args, **kw): return _mk_expect(exc, *args, **kw)
    class _NullCM:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    for name in dir(TC):
        if name.startswith(('assertRaises', 'assertWarns')):
            setattr(TC, name, staticmethod(_expect_regex) if name.endswith('Regex') else staticmethod(_mk_expect))
        elif name in ('assertLogs', 'assertNoLogs'):
            setattr(TC, name, lambda self, *a, **k: _NullCM())
        elif name.startswith(('assert', 'fail')) and callable(getattr(TC, name)) and name != 'failureException':
            setattr(TC, name, lambda self, *a, **k: None)

def _from_solution(tb):
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == '<sol>': return True
        tb = tb.tb_next
    return False

class _Result(unittest.TestResult):
    def __init__(self):
        super().__init__(); self.sol_err = 0; self.other_err = 0; self.n_ok = 0; self.per = {}
    def addError(self, test, err):
        super().addError(test, err)
        s = _from_solution(err[2]); self.sol_err += int(s); self.other_err += int(not s)
        self.per[test.id()] = 'sol_error' if s else 'other_error'
    def addFailure(self, test, err):
        super().addFailure(test, err); self.per[test.id()] = 'fail'
    def addSuccess(self, test):
        super().addSuccess(test); self.n_ok += 1; self.per[test.id()] = 'ok'

out = {'mode': _MODE, 'import_ok': False, 'traces': [], 'concat': '', 'sol_err': 0, 'other_err': 0,
       'n_exposed': len(_EXPOSED), 'n_ok': 0, 'per': {}, 'harness_exc': None}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        # a REAL module named __bcb__ (registered in sys.modules), so solutions whose functions get pickled
        # (multiprocessing.Pool etc.) work exactly as in the label run (audit M1: BCB/205, BCB/363)
        _bm = types.ModuleType('__bcb__'); sys.modules['__bcb__'] = _bm; ns = _bm.__dict__
        ns['__file__'] = _SOL_P   # audit 2 m1: label run executes a real file, so __file__ exists there too
        try:
            exec(compile(_SOL, '<sol>', 'exec'), ns)
            out['import_ok'] = True
        except BaseException as e:
            out['harness_exc'] = f"IMPORT_FAIL:{type(e).__name__}"
            raise
        test_src = _TEST
        if _MODE in ('crash', 'trace'):
            tree = _StripAsserts().visit(ast.parse(_TEST)); ast.fix_missing_locations(tree)
            code_t = compile(tree, '<test>', 'exec')
            _neutralise_assertions()
        else:
            code_t = compile(_TEST, '<test>', 'exec')
        exec(code_t, ns)
        mod = types.ModuleType('bcbmod'); mod.__dict__.update(ns)
        loader = unittest.TestLoader()
        tests = {}
        for t in loader.loadTestsFromModule(mod):
            for tc in (t if isinstance(t, unittest.TestSuite) else [t]):
                for x in (tc if isinstance(tc, unittest.TestSuite) else [tc]):
                    tests[f"{type(x).__name__}.{x._testMethodName}"] = x
        res = _Result()
        for mid in _EXPOSED:                       # exposed methods only, in the given order
            x = tests.get(mid)
            if x is None: continue
            _EV.clear()
            if _MODE == 'trace': sys.settrace(_t)
            try:
                x.run(res)
            finally:
                if _MODE == 'trace': sys.settrace(None)
            if _MODE == 'trace':
                out['traces'].append('\\n'.join(_EV) if _EV else 'no_events')
        out.update(sol_err=res.sol_err, other_err=res.other_err, n_ok=res.n_ok, per=res.per)
except BaseException as e:
    if out['harness_exc'] is None: out['harness_exc'] = f"HARNESS_EXC:{type(e).__name__}"
if _MODE == 'trace':
    ev = []
    for tr in out['traces']:
        if tr != 'no_events': ev.extend(tr.split('\\n'))
    out['concat'] = '\\n'.join(ev[:_CAP]) if ev else 'no_events'
json.dump(out, open(_OUT, 'w'))
"""

def _bcb_methods(test_src):
    try:
        tree = _ast_l.parse(test_src)
    except SyntaxError:
        return []
    out = []
    for c in tree.body:
        if isinstance(c, _ast_l.ClassDef):
            out += [f"{c.name}.{f.name}" for f in c.body
                    if isinstance(f, (_ast_l.FunctionDef, _ast_l.AsyncFunctionDef)) and f.name.startswith('test')]
    return out

def _bcb_calls(test_src, methods, entry):
    want = {m.split('.', 1)[1] for m in methods}
    calls = []
    try:
        tree = _ast_l.parse(test_src)
    except SyntaxError:
        return calls
    for c in tree.body:
        if not isinstance(c, _ast_l.ClassDef): continue
        for f in c.body:
            if isinstance(f, (_ast_l.FunctionDef, _ast_l.AsyncFunctionDef)) and f.name in want:
                for n in _ast_l.walk(f):
                    if isinstance(n, _ast_l.Call) and isinstance(n.func, _ast_l.Name) and n.func.id == entry:
                        s = _ast_l.unparse(n)[:2000]
                        if s not in calls: calls.append(s)
    return calls

_BCB_EXP_MEMO = {}

def bcb_exposed(sol_code, test_src, exposed, mode, timeout=ICPC_BCB_EXPOSED_TIMEOUT_S):
    key = (sol_code, test_src, tuple(exposed), mode, timeout)
    if key in _BCB_EXP_MEMO: return _BCB_EXP_MEMO[key]
    cwd = _tf_l.mkdtemp(prefix='bcb_exp_')
    res = None
    try:
        rd = os.path.join(cwd, 'run'); os.makedirs(rd)
        for name, text in (('sol.py', sol_code), ('test.py', test_src), ('runner.py', _BCB_EXPOSED_RUNNER),
                           ('exposed.json', _json_l.dumps(list(exposed)))):
            p = os.path.join(rd, name); open(p, 'w').write(text); os.chmod(p, 0o644)
        outp = os.path.join(rd, 'out.json')
        try:
            _run_killpg([BCB_PY, os.path.join(rd, 'runner.py'), os.path.join(rd, 'sol.py'),
                       os.path.join(rd, 'test.py'), outp, mode, os.path.join(rd, 'exposed.json')],
                      capture_output=True, text=True, errors='replace', timeout=timeout, cwd=cwd, **_sandbox_kw(cwd))
            res = _json_l.load(open(outp)) if os.path.exists(outp) else {'harness_exc': 'NO_OUTPUT'}
        except _sp_l.TimeoutExpired:
            res = {'timeout': True}
        except Exception as e:
            res = {'harness_exc': f"RUNNER_{type(e).__name__}"}
    finally:
        _sh_l.rmtree(cwd, ignore_errors=True)
    res.setdefault('timeout', False)
    _BCB_EXP_MEMO[key] = res
    return res

def _collect_trace_only_impl(sol, assertions, entry_point, timeout=5):
    events = []
    def _t(frame, event, arg):
        if frame.f_code.co_filename != '<s>': return None
        if len(events) >= 300: sys.settrace(None); raise RuntimeError()
        fn = frame.f_code.co_name; ln = frame.f_lineno; locs = frame.f_locals
        if event == 'call':
            events.append(f"CALL:{fn}:args={','.join(list(locs.keys())[:6])}")
        elif event == 'line':
            if TRACE_MODE == 'cf_state':
                ts = ','.join(f"{k}={_concrete_val(v)}" for k,v in locs.items()
                             if isinstance(v, _PRIM) and not k.startswith('_'))[:160]
            else:
                ts = ','.join(k for k,v in locs.items()
                             if isinstance(v, _PRIM) and not k.startswith('_'))[:80]
            events.append(f"LINE:{fn}:L{ln}:{ts}")
        elif event == 'return':
            events.append(f"RET:{fn}:{_safe_repr(arg)}")
        elif event == 'exception':
            events.append(f"EXC:{fn}:L{ln}:{arg[0].__name__ if arg and arg[0] else 'unk'}")
        return _t

    calls = [c for c in (_strip_assert_to_call(a, entry_point) for a in assertions) if c]
    ns_tr = {}
    try:
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf), _ctx.redirect_stderr(buf):
            try:
                with _time_limit(timeout): exec(compile(sol, '<s>', 'exec'), ns_tr)
            except _ExecTimeout:
                TIMEOUT_COUNTS['module_exec'] += 1; events.append("CALLEXC:TimeoutError"); raise
            if entry_point and entry_point in ns_tr: ns_tr['candidate'] = ns_tr[entry_point]
            for ci, c in enumerate(calls):
                runner = (f'def _run{ci}():\n    {c}\n_run{ci}()')
                try:
                    with _time_limit(timeout):
                        sys.settrace(_t)
                        try:
                            exec(compile(runner, '<run>', 'exec'), ns_tr)
                        finally:
                            sys.settrace(None)
                except _ExecTimeout:
                    sys.settrace(None); TIMEOUT_COUNTS['trace_calls'] += 1
                    events.append("CALLEXC:TimeoutError")
                except (Exception, SystemExit) as _ex:
                    events.append(f"CALLEXC:{type(_ex).__name__}")
                finally:
                    sys.settrace(None)
    except (Exception, _ExecTimeout, SystemExit):
        sys.settrace(None)
    trace = ('\n'.join(events[:300]) if events
             else ('no_calls' if not calls else 'no_events'))
    return trace

if globals().get('TRACE_LCB_LINES', True):
    collect_trace_lcb = collect_trace_lcb_lines
