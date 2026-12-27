"""Stage 34 uses the same local session, physics and replay protocol as stage 33."""
import argparse
from pathlib import Path
from balanced import Balanced
from station33 import Station, lab24, check


class MarginStation(Station):
    factory=Balanced


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    args=ap.parse_args()
    lab24.serve(args.root.resolve(),args.port,MarginStation,check)
