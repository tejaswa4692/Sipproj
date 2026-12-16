"""Run with: python main.py"""
from simulation import Simulation
from dashboard import Dashboard

if __name__ == "__main__":
    Dashboard(Simulation()).run()
