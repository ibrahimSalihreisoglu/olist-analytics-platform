"""Run the whole pipeline in one command:  python -m src.run_pipeline"""
from src import export_for_bi, load_data, report, train_delay_model

if __name__ == "__main__":
    load_data.main()
    train_delay_model.main()
    export_for_bi.main()
    report.main()
