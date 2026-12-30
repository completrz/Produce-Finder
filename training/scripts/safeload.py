import pickle,types,torch,collections
class U(pickle.Unpickler):
    ok={('collections','OrderedDict'):collections.OrderedDict,('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2}
    def find_class(s,m,n):
        if (m,n) in s.ok: return s.ok[m,n]
        if m=='torch' and n.endswith('Storage'): return getattr(torch,n)
        raise pickle.UnpicklingError(f'blocked {m}.{n}')
pm=types.ModuleType('pm'); pm.Unpickler=U; pm.load=lambda f,**k:U(f,**k).load(); pm.UnpicklingError=pickle.UnpicklingError
def load(p): return torch.load(p,pickle_module=pm,weights_only=False)
