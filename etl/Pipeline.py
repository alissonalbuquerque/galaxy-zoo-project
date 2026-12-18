from pathlib import Path
import shutil
from info import Log
from PIL import Image
import pandas as pd

class Pipeline:

    def __init__(self):
        self.directory_base = Path(__file__).resolve().parent.parent
        self.input_path = {
            'train' : self.directory_base / 'data/input/galaxy-zoo-the-galaxy-challenge/images_training_rev1',
        }
        self.output_path = {
            'refs'  : self.directory_base / 'data/datasets/refs',
            'test'  : self.directory_base / 'data/datasets/test',
            'train' : self.directory_base / 'data/datasets/train',
            'validation'  : self.directory_base / 'data/datasets/validation'
        }


    def clear_directory(self, path: Path):
        Log.divider()
        Log.info("Limpando diretório...")
        Log.info(flag=None, message=path)
        
        if path.exists():
            shutil.rmtree(path)

        path.mkdir(parents=True, exist_ok=True)

        Log.success("Diretório limpo com Sucesso!!!")
        Log.divider()


    def resize_images(self, path_input: Path, path_output: Path, ref_file: str):

        Log.divider('-')
        Log.info("Revisando diretório de saída...")
        Log.info("Dimensionando imagens: (424x424) -> (224x224)")
        Log.info(message=f"Entrada: {path_input}", flag=None)
        Log.info(message=f"Saída: {path_output}", flag=None)

        file_path = self.output_path['refs'] / ref_file

        path_output.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(file_path)

        galaxy_ids = df['GalaxyID'].to_numpy()

        for id in galaxy_ids:

            file = path_input / f"{id}.jpg"

            with Image.open(file) as image:
                image = image.resize(
                    size=(224, 224),
                    resample=Image.Resampling.LANCZOS
                )
                image.save(path_output / file.name)

        Log.success("Imagens dimensionadas com Sucesso!!!")
        Log.divider('-')


    def run_test(self):
        Log.info("Executanto Dimensionamento: Teste...")
        Log.divider('=')
        self.clear_directory(self.output_path['test'])
        self.resize_images(path_input=self.input_path['train'], path_output=self.output_path['test'], ref_file='test.csv')
        Log.divider('=')


    def run_train(self):
        Log.info("Executanto Dimensionamento: Treinamento...")
        Log.divider('=')
        self.clear_directory(self.output_path['train'])
        self.resize_images(path_input=self.input_path['train'], path_output=self.output_path['train'], ref_file='train.csv')
        Log.divider('=')


    def run_validation(self):
        Log.info("Executanto Dimensionamento: Validação...")
        Log.divider('=')
        self.clear_directory(self.output_path['validation'])
        self.resize_images(path_input=self.input_path['train'], path_output=self.output_path['validation'], ref_file='validation.csv')
        Log.divider('=')
