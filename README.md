# Instruções Projeto

Segue as instruções para execução do projeto em ambientes replicados

## Dados do Kaggle

OBS: os dados usados no experimento estão disponíveis no Kaggle no seguinte endereço:
  - Galaxy Zoo - The Galaxy Challenge: https://www.kaggle.com/competitions/galaxy-zoo-the-galaxy-challenge

Os dados devem ser extraídos na seguinte pasta para o tratamento adequado do .zip, especificamente das imagens separadas e transformadas:
  - diretório de despejo dos dados brutos: [root]/data/input/galaxy-zoo-the-galaxy-challenge


## Configuração de Ambiente Virtual

```bash
# 1. Criação de venv
python3 -m .venv .venv
```

```bash
# 2. Ativação / Cancelamento do venv

source .venv/bin/activate
deactivate
```

```bash
# 3. Registro de Bibliotecas para Possível atualização (opcional)
pip freeze > requirements.txt
```

```bash
# 4. Execução de ETL
python3 -m etl.main
```

```bash
# 5. Execução de Models
python3 -m models.main
```

## Descrição de Pacotes | Diretórios

```bash
galaxy-zoo-project/
├── data/              # Armazenamento dos dados ['best_models: PyTorch Weights' | 'datasets: arquivos de saida do processo de etl' | 
                       # 'input: dados bronze por Kaggle' | 'metrics: dados de metrica do modelo treinado']
├── etl/               # Processos de extração, transformação e carga : módulo de tratamento dos dados brutos vindo do Kaggle
├── info/              # Camada auxiliar para logs de execução : módulo para acompanhamento em terminal das camadas de execução
├── models/            # Modelos utilizados pelo projeto: módulo para configuração e extração de pesos e metricas dos modelos
├── scripts/           # Scripts de execução e automação: scripts auxiliares para extração de informações dos dados (extração: Google Colab)
├── README.md          # Documentação principal do projeto: instruções do projeto
└── requirements.txt   # Dependências Python : replicação de ambiente usado no projeto
```

## ETL

- **Pipe: Pipeline**
- [x] **Pipe:** _resolvers_ para caminhos de dados de entrada e saída
- [x] **Pipe:** _move_ arquivos de referencia de _input_ para _output_
- [x] **Pipe:** _extract, transform, load_ imagens (hodoult)


```text
- Transformação da Base de Imagens [GalaxyZoo2]

-- Entrada [Original]
  Canal     : RGB(3, 424, 424)
  Resolução : 424x424

-- Saída [Resized]
  Canal     : Grayscale(1, 224, 224)
  Resolução : 224x224

- Metadados
  -- Entrada [Original]

  {
    "format": "JPEG",
    "standard": "JFIF 1.01",
    "resolution": {
      "width": 424,
      "height": 424,
      "unit": "pixels"
    },
    "dpi": {
      "horizontal": 96,
      "vertical": 96
    },
    "segment_length": 16,
    "encoding": {
      "type": "baseline",
      "precision": 8
    },
    "components": 3,
    "channels": "RGB"
  }

-- Saída [Resized]

  {
    "format": "JPEG",
    "standard": "JFIF 1.01",
    "resolution": {
      "width": 224,
      "height": 224,
      "unit": "pixels"
    },
    "dpi": {
      "horizontal": 96,
      "vertical": 96
    },
    "segment_length": 16,
    "encoding": {
      "type": "baseline",
      "precision": 8
    },
    "components": 3,
    "channels": "RGB",
    "resampling": "LANCZOS"
  }
```

```
- Objetivos da Base de Imagens [GalaxyZoo2] Dimensionada

- A resolução (224 x 224) é um formato com relação [tamanho x qualidade] para modelos de visão computacional convencional. Muitos modelos de visão computacional usam esa resolução como entrada.

- O tamanho é aceito em todas as arquiteturas de acordo com os seus respectivos modelos para o experimento:

| Arquitetura        | Modelo          |
| ------------------ | --------------- |
| CNN Tradicional    | ResNet18        |
| CNN Eficiente      | MobileNetV3     |
| Vision Non-Trained | DeiT-Tiny       |
| Vision Pré-Trained | DINOv2 ViT-S/14 |

- O redimensionamento de (424 x 424) para (224 x 224) apresenta um depempenho melhor em relação ao tempo de treinamento dos modelos devido a quantidade de pixels que serão processados:

| Resolução | Qtd de Pixels | Variação (%) | Amostra por Canal (ch) |
|:---------:|--------------:|-------------:|-----------------------:|
| 424 × 424 | 179.776       | 100.00%      | Original/ch            |
| 224 × 224 | 50.176        |  72.10%      | Dimensionada/ch        |

```