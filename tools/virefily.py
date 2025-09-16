
# class Verify():
#     def __init__(self):
        
def verify(test_sentences,tgt,output):
    corr,err=0
    for stentence in test_sentences:
        translate_output=tra
        if output==tgt[i]:
            corr+=1
        else:
            err+=1            
    return corr/(tgt.size(0))