"""Local, isolated sensor trials on the existing per-tab station."""
import argparse
from pathlib import Path
from sensor38 import Sensor
from station37 import TrialStation, Trials, lab24, check, signature


class Transport(Trials):
    def create(self,msg):
        if msg.get('task')!='sensor':
            return super().create(msg)
        stamp=signature()
        c=Sensor(msg.get('profile','mixed'),msg.get('seed'),
                 filtering=msg.get('filtering','median'))
        if stamp!=signature():
            raise ValueError('Model changed during initialization')
        return c


class SensorStation(TrialStation):
    factory=Transport()
    sensor_link=True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--port',type=int,default=0)
    a=p.parse_args()
    lab24.serve(a.root.resolve(),a.port,SensorStation,check)
