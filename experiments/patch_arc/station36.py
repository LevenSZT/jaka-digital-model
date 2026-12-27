"""Local XYZ station with an independent arc session and the existing ring mode."""
import argparse
from pathlib import Path
from arc36 import Arc
from station35 import Factory, PairStation, check, lab24, signature


class Tasks(Factory):
    def create(self,msg):
        task=msg.get('task','rings')
        if task=='rings':
            return super().create(msg)
        if task!='arc':
            raise ValueError('Unknown experiment')
        stamp=signature()
        c=Arc()
        if stamp!=signature():
            raise ValueError('Model changed during initialization')
        return c


class ArcStation(PairStation):
    factory=Tasks()
    arc_link=True


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    args=ap.parse_args()
    lab24.serve(args.root.resolve(),args.port,ArcStation,check)
