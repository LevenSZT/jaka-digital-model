"""Local station for matched C7 feedback and fixed-angle trials."""
import argparse
from pathlib import Path
from servo37 import Servo
from station36 import ArcStation, Tasks, lab24, check, signature


class Trials(Tasks):
    def create(self,msg):
        if msg.get('task')!='servo':
            return super().create(msg)
        stamp=signature()
        c=Servo(msg.get('policy','servo'),msg.get('seed'))
        if signature()!=stamp:
            raise ValueError('Model changed during initialization')
        return c


class TrialStation(ArcStation):
    factory=Trials()
    servo_link=True


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    args=ap.parse_args()
    lab24.serve(args.root.resolve(),args.port,TrialStation,check)
