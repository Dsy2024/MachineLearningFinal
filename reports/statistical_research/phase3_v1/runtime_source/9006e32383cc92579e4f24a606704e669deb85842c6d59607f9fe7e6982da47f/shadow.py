"""Explicit research-shadow refresh, never a production submission command."""
import argparse
from threadpoolctl import threadpool_limits
from src.statistical_research.core import Data,load_config,protected_files,verify_protected
from src.statistical_research.prospective import run,exploratory

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/statistical_research.json');p.add_argument('--cohort',choices=['primary','exploratory'],default='primary');a=p.parse_args();cfg=load_config(a.config);before=protected_files()
    with threadpool_limits(limits=cfg['n_jobs']):result=(exploratory if a.cohort=='exploratory' else run)(Data(cfg))
    verify_protected(before);print(result)

if __name__=='__main__':main()
