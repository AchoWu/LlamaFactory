pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118
# 安装vllm版本，安装过程中会自动安装transformers==4.57.1
pip install vllm==0.8.2
# 安装项目需要的其他依赖项
pip install -e ".[torch,metrics]"
pip3 install deepspeed==0.16.9
