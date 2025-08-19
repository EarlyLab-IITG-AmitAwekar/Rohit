conda create -n pk_NER python=3.10
conda activate pk_NER
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets seqeval numpy scikit-learn evaluate accelerate -U
