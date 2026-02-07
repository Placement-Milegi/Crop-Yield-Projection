import subprocess
import sys
import os
import logging
from datetime import datetime


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)


# Setup logging
os.makedirs('Logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def run_stage(stage_script, stage_name):
    logger.info(f"\n{'='*60}")
    logger.info(f"Running {stage_name}")
    logger.info(f"{'='*60}\n")
    
    try:
        result = subprocess.run(
            [sys.executable, stage_script],
            check=True,
            capture_output=True,
            text=True
        )
        
        logger.info(result.stdout)
        
        if result.stderr:
            logger.warning(f"Warnings from {stage_name}:\n{result.stderr}")
        
        logger.info(f"\n✓ {stage_name} completed successfully!\n")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"\n✗ {stage_name} failed!")
        logger.error(f"Error output:\n{e.stderr}")
        logger.error(f"Return code: {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"\n✗ Unexpected error in {stage_name}: {str(e)}")
        return False


def main():
    start_time = datetime.now()
    
    logger.info("\n" + "="*60)
    logger.info("CROP YIELD PREDICTION - MLOps PIPELINE")
    logger.info("="*60)
    logger.info(f"Pipeline started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Define pipeline stages
    stages = [
        ('SRC/01_load_data.py', 'Stage 1: Data Loading'),
        ('SRC/02_preprocess.py', 'Stage 2: Data Preprocessing'),
        ('SRC/03_train.py', 'Stage 3: Model Training'),
        ('SRC/04_evaluate.py', 'Stage 4: Model Evaluation'),
        ('SRC/05_select_best_model.py', 'Stage 5: Best Model Selection')
    ]
    
    # Run each stage
    successful_stages = 0
    
    for stage_script, stage_name in stages:
        success = run_stage(stage_script, stage_name)
        
        if success:
            successful_stages += 1
        else:
            logger.error(f"\nPipeline stopped at {stage_name}")
            break
    
    # Calculate execution time
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Final summary
    logger.info("\n" + "="*60)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*60)
    logger.info(f"Completed stages: {successful_stages}/{len(stages)}")
    logger.info(f"Pipeline started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Pipeline ended: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total duration: {duration}")
    
    if successful_stages == len(stages):
        logger.info("\n✓ PIPELINE COMPLETED SUCCESSFULLY! ✓")
        logger.info("\nOutputs:")
        logger.info("  - Best Model: Models/best_model.pkl")
        logger.info("  - Scaler: Models/scaler.pkl")
        logger.info("  - Metrics: Reports/model_metrics.json")
        logger.info("  - Performance: Reports/performance.csv")
        logger.info("  - Plots: Reports/performance_plots.png")
        logger.info("  - Model Card: Reports/MODEL_CARD.txt")
        return 0
    else:
        logger.error("\n✗ PIPELINE FAILED ✗")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
