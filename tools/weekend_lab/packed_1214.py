"""Private word/slot checks, logical coordinates only. No writes to model parameters."""
def nibble(raw,position,code,*,owner,start,end):
    if not start<=owner<end or not 0<=position<2*len(raw) or not 0<=code<16:
        raise ValueError('OUT_OF_SHARD')
    data=bytearray(raw)
    i=position//2
    shift=4*(position%2)
    data[i]=(data[i] & ~(15<<shift)) | (code<<shift)
    return bytes(data)

def slot(page,index,logical,shared,owner,start,end):
    if shared or not 0<=index<logical or (index+1)*320>len(page):
        raise ValueError('NOT_PRIVATE')
    offset=index*320
    codes=page[offset:offset+256]
    changed=nibble(codes,511,(codes[-1]>>4)^1,owner=owner,start=start,end=end)
    return page[:offset]+changed+page[offset+256:]

def tests():
    word=bytes.fromhex('01234567')
    for pos in range(8):
        n=pos//2
        code=(word[n]>>(4*(pos%2)))&15
        changed=nibble(word,pos,code^1,owner=7,start=4,end=8)
        assert int.from_bytes(changed,'little')^int.from_bytes(word,'little')==1<<(pos*4)
        assert nibble(changed,pos,code,owner=7,start=4,end=8)==word
    page=bytes(range(160))*6
    assert slot(slot(page,1,2,False,0,0,1),1,2,False,0,0,1)==page
    for v in [(2,2,False,0),(0,2,True,0),(1,2,False,1)]:
        try:slot(page,*v,0,1)
        except ValueError:continue
        raise AssertionError(v)
    return True

if __name__=='__main__':print(tests())
