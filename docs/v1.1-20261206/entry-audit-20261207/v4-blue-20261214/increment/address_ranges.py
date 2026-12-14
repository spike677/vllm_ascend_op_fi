"""Byte intervals of real inputs. Never equate a storage base with a read."""
def intervals(t,limit=4096):
    if not t.numel():return ()
    size=t.element_size()
    pieces=[(t.data_ptr(),t.data_ptr()+size)]
    for stride,n in sorted(zip(t.stride(),t.shape)):
        if n<=1 or stride==0:continue
        step=stride*size
        if step<0:return None
        if len(pieces)==1 and step<=pieces[0][1]-pieces[0][0]:
            pieces=[(pieces[0][0],pieces[0][1]+(n-1)*step)]
        elif len(pieces)*n<=limit:
            pieces=sorted((a+i*step,b+i*step) for i in range(n) for a,b in pieces)
        else:return None
    return pieces

def overlap(a,b):
    if a.device!=b.device or not a.numel() or not b.numel():return False
    if a.untyped_storage().data_ptr()!=b.untyped_storage().data_ptr():return False
    x,y=intervals(a),intervals(b)
    if x is None or y is None:return None
    i=j=0
    while i<len(x) and j<len(y):
        if x[i][1]<=y[j][0]:i+=1
        elif y[j][1]<=x[i][0]:j+=1
        else:return True
    return False
