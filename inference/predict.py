import argparse
from pathlib import Path
from ultralytics import YOLO
p=argparse.ArgumentParser()
p.add_argument('--weights',default=str(Path(__file__).resolve().parents[1] / 'models' / 'best.pt'))
p.add_argument('--source',required=True)
p.add_argument('--conf',type=float,default=0.25)
p.add_argument('--imgsz',type=int,default=640)
p.add_argument('--device',default='cpu')
p.add_argument('--output',default='predictions')
a=p.parse_args()
YOLO(a.weights).predict(source=a.source,conf=a.conf,imgsz=a.imgsz,device=a.device,save=True,save_txt=True,save_conf=True,project=a.output,name='detect',exist_ok=False)
