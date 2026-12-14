"""Portable YOLO11s full training on the cleaned 13-class product dataset."""
import argparse,os,json,time,hashlib,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'runtime/ultralytics_config'))

def check_data():
 import yaml
 from PIL import Image
 dataset=ROOT/'dataset';cfg=yaml.safe_load((dataset/'data.yaml').read_text());assert len(cfg['names'])==13
 totals={}
 for split in ['train','val','test']:
  images=sorted((dataset/'images'/split).glob('*.jpg'));labels=list((dataset/'labels'/split).glob('*.txt'));assert len(images)==len(labels),(split,'unpaired files')
  for ip in images:
   with Image.open(ip) as im:im.verify()
   lp=dataset/'labels'/split/(ip.stem+'.txt');assert lp.exists(),lp
   for line in lp.read_text().splitlines():
    if not line.strip():continue
    vals=line.split();assert len(vals)==5,lp;c=int(vals[0]);x,y,w,h=map(float,vals[1:]);assert 0<=c<13 and w>0 and h>0 and x-w/2>=-1e-6 and y-h/2>=-1e-6 and x+w/2<=1.000001 and y+h/2<=1.000001,lp
  totals[split]=len(images)
 assert totals=={'train':591,'val':66,'test':64},totals
 assert not list((dataset/'images/val').glob('new_*')) and not list((dataset/'images/test').glob('new_*'))
 print('Data checks passed:',totals,flush=True);return cfg

def check_gpu(index):
 import torch,torchvision
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install the CUDA PyTorch build from START_HERE.txt.')
 name=torch.cuda.get_device_name(index);cap=torch.cuda.get_device_capability(index);print('GPU:',name,'capability:',cap,'torch:',torch.__version__,'CUDA:',torch.version.cuda,flush=True)
 # Real CUDA and torchvision kernels catch mismatched CPU-only or unsupported Blackwell wheels.
 with torch.cuda.device(index):
  x=torch.ones((32,32),device=f'cuda:{index}',dtype=torch.float16);assert (x@x).sum().item()>0
  torchvision.ops.nms(torch.tensor([[0.,0.,20.,20.]],device=f'cuda:{index}'),torch.tensor([.9],device=f'cuda:{index}'),.5);torch.cuda.synchronize()
 return {'gpu':name,'capability':cap,'total_vram_GiB':torch.cuda.get_device_properties(index).total_memory/2**30,'torch':torch.__version__,'cuda':torch.version.cuda}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch',type=int,default=8);ap.add_argument('--epochs',type=int,default=120);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--device',type=int,default=0);ap.add_argument('--seed',type=int,default=20261211);ap.add_argument('--name',default='objects_clean_v2');ap.add_argument('--check-data-only',action='store_true');ap.add_argument('--check-env',action='store_true');ap.add_argument('--resume',type=str);ap.add_argument('--test',type=str);args=ap.parse_args();cfg=check_data()
 if args.check_data_only:return
 gpu=check_gpu(args.device)
 if args.check_env:return
 import torch
 from ultralytics import YOLO
 if args.test:
  p=Path(args.test).resolve();assert p.is_file(),p;model=YOLO(str(p));expected={int(k):v for k,v in cfg['names'].items()};assert model.names==expected,'Test checkpoint class mapping mismatch'
  model.val(data=str(ROOT/'dataset/data.yaml'),split='test',imgsz=640,batch=args.batch,device=args.device,workers=args.workers,project=str(ROOT/'runs'),name='selected_model_test',plots=True);return
 if args.resume:
  p=Path(args.resume).resolve();assert p.is_file(),p;YOLO(str(p)).train(resume=True,device=args.device,batch=args.batch,workers=args.workers);return
 weights=ROOT/'weights/yolo11s.pt';assert weights.is_file() and weights.stat().st_size>1024,'Missing pretrained weights'
 source=json.load(open(ROOT/'weights/source.json'));assert hashlib.sha256(weights.read_bytes()).hexdigest()==source['sha256'],'Pretrained weight checksum mismatch'
 model=YOLO(str(weights));assert len(model.names)==80,'Expected bundled COCO pretrained initialization'
 started=time.time();memory=[]
 def observe(trainer):
  mem={'epoch':int(trainer.epoch)+1,'elapsed_seconds':round(time.time()-started,1),'allocated_peak_GiB':round(torch.cuda.max_memory_allocated(args.device)/2**30,3),'reserved_peak_GiB':round(torch.cuda.max_memory_reserved(args.device)/2**30,3)};memory.append(mem);dest=Path(trainer.save_dir);(dest/'hardware_and_memory.json').write_text(json.dumps({'hardware':gpu,'epochs':memory},indent=2))
 model.add_callback('on_train_epoch_end',observe)
 model.train(data=str(ROOT/'dataset/data.yaml'),epochs=args.epochs,patience=30,imgsz=640,batch=args.batch,device=args.device,workers=args.workers,cache=False,optimizer='AdamW',lr0=.0006,lrf=.01,weight_decay=.0005,warmup_epochs=3,warmup_bias_lr=0.0,nbs=64,freeze=0,resume=False,cls_remap=False,amp=True,seed=args.seed,deterministic=True,mosaic=.5,close_mosaic=10,mixup=0,copy_paste=0,hsv_h=.005,hsv_s=.35,hsv_v=.25,degrees=10,translate=.1,scale=.4,fliplr=0,flipud=0,project=str(ROOT/'runs'),name=args.name,exist_ok=False,plots=True,save=True,save_period=10)
 print('Finished. Trained checkpoints:',Path(model.trainer.save_dir)/'weights',flush=True)
if __name__=='__main__':
 import multiprocessing
 multiprocessing.freeze_support()
 main()
