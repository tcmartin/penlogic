from pathlib import Path
import gguf
for p in [next(Path('/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS').glob('*00001*.gguf')),next(Path('/srv/ai/models/muse-glimmer-1.5-30b').glob('Muse*.gguf'))]:
 r=gguf.GGUFReader(p)
 t=next(t for t in r.tensors if t.name=='token_embd.weight')
 print(p,t.tensor_type,t.data.shape,r.fields['tokenizer.ggml.model'].contents())
 tok=r.fields['tokenizer.ggml.tokens']
 print(tok.contents(1234),len(tok.data))
 print(gguf.dequantize(t.data[0:1],t.tensor_type).shape)
