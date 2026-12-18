import torch
import platform
from info.Log import Log

CUDA = "cuda"

class Nvidia:

    def torch_info(self) -> None:
        Log.divider('=')
        Log.info('Informações do PyTorch')
        Log.divider('-')
        Log.info(f'Versão do PyTorch: {torch.__version__}')
        Log.info(f'Disponibilidade da GPU: {torch.cuda.is_available()}')
        Log.divider('=')
        

    def cpu_info(self) -> None:
        Log.divider('=')
        Log.info('Informações do Dispositivo')
        Log.info(f'Nome do Processador: {platform.processor()}')


    def gpu_info(self) -> None:
        gpu = torch.cuda.get_device_properties(0)

        Log.divider('=')
        Log.info('Informações do Dispositivo')
        Log.divider('-')

        Log.info(f'GPU Ativa: {torch.cuda.is_available()}')
        Log.info(f'Nome: {gpu.name}')
        Log.info(f'Dispositivo: CUDA')
        Log.info(f'Memória de Vídeo: {gpu.total_memory / 1024**3:.2f} GB')
        Log.info(f'Multiprocessadores: {gpu.multi_processor_count}')
        Log.info(f'Capacidade de Computação: Min: {gpu.minor} Max: {gpu.major}')
        Log.info(f'Memória Compartilhada: {gpu.shared_memory_per_block / 1024:.2f} KB')

        Log.divider('=')
        

    def info(self) -> None:
        self.torch_info()
        self.cpu_info() if not torch.cuda.is_available() else self.gpu_info()


    def gpu_device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

