"""Full reproducible local analysis from original UCI archive."""
from src.prepare import prepare
from src.model import train
from src.forecast import run
from src.visualize import main as charts
from src.predict import replay_classification,replay_forecast
def main():
    a,known,q=prepare();train(known);run(a);charts()
    print('Holdout classification replay:',replay_classification());print('Holdout forecast replay:',replay_forecast())
if __name__=='__main__':main()
