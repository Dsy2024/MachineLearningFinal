"""Explicit research-shadow refresh, never a production submission command."""
import argparse
from threadpoolctl import threadpool_limits
from src.statistical_research.core import Data,load_config,protected_files,verify_protected
from src.statistical_research.prospective import run

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/statistical_research.json');a=p.parse_args();cfg=load_config(a.config);before=protected_files()
    with threadpool_limits(limits=cfg['n_jobs']):result=run(Data(cfg))
    verify_protected(before);print(result)

if __name__=='__main__':main()
