from pathlib import Path
import sys,torch,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); from src.diffusion_model import ConditionalUNet
R=Path(__file__).resolve().parents[1]; torch.manual_seed(42); model=ConditionalUNet(); path=R/'results'/'initial_model.pt'; torch.save(model.state_dict(),path); h=hashlib.sha256(path.read_bytes()).hexdigest(); (R/'results'/'initial_model.json').write_text(json.dumps({'seed':42,'sha256':h,'parameters':sum(p.numel() for p in model.parameters())},indent=2),encoding='utf-8'); print(h)
