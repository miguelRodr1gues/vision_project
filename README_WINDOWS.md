# Thymio Maze Navigation — Native Windows 11 + Python

Versão migrada para **Windows 11 + Python nativo**, sem qualquer dependência de ROS 2 ou WSL2. A comunicação com o robô físico **Thymio II** é feita diretamente por USB através de `thymiodirect` em `thymio_maze/robot/thymio_driver.py`.

## Arquitetura Modular

```text
thymio_windows/
├── config/
│   ├── thymio_params.yaml          # Porta COM, ganhos dos motores, odometria e modo reativo
│   ├── navigation_params.yaml      # Mapa, limiares IR e ganhos PD de navegação
│   └── vision_params.yaml          # Parâmetros da câmara ArUco (opcional)
├── maps/aruco_markers/             # Marcadores ArUco prontos a imprimir
├── scripts/
│   └── test_thymio_hardware.py     # Teste seguro de USB, sensores, LEDs e motores
├── thymio_maze/
│   ├── config_loader.py            # Carregador YAML multiplataforma (pathlib)
│   ├── robot/
│   │   ├── thymio_driver.py        # Comunicação direta USB com Thymio II (thymiodirect)
│   │   ├── simulated_driver.py     # Driver simulado para testes sem hardware
│   │   ├── odometry.py             # Odometria diferencial + fusão opcional com visão
│   │   └── obstacle_avoidance.py   # Modo reativo isolado
│   ├── navigation/
│   │   ├── mapping.py              # Gerador DFS, leitura de ficheiros e MazeMap
│   │   ├── path_planning.py        # Algoritmo A* (heurística de Manhattan + obstáculos)
│   │   ├── obstacle_manager.py     # Projeção dos 5 sensores IR frontais para a grelha
│   │   ├── navigation.py           # Controlador de movimento ligado diretamente a thymio_driver.py
│   │   ├── vision_localization.py  # Localização opcional por homografia ArUco (OpenCV)
│   │   └── generate_aruco_markers.py
│   └── visualization/
│       ├── state_bridge.py         # Ponte thread-safe entre controlador e Pygame
│       └── pygame_visualizer.py    # Interface gráfica Pygame em tempo real
├── main.py                         # Ponto de entrada único
└── requirements.txt
```

---

## 1. Instalação no Windows 11

1. Instale **Python 3.10, 3.11 ou 3.12** a partir de https://www.python.org/downloads/ (marque **"Add Python to PATH"** durante a instalação).
2. Copie a pasta `thymio_windows` para o Windows (ex.: `C:\Projects\thymio_windows`).
3. Abra o **PowerShell** na pasta `thymio_windows` e crie um ambiente virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Se o PowerShell bloquear a ativação do ambiente virtual, execute uma vez: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.)*

---

## 2. Ligação do Thymio II por USB no Windows 11

1. Ligue o **Thymio II** (mantenha o botão central premido até acender).
2. Conecte o cabo USB (ou o dongle wireless Thymio) diretamente ao PC com Windows 11.
3. No **Gestor de Dispositivos** (*Device Manager* → **Portas (COM e LPT)**), confirme que aparece uma porta série USB (por exemplo, `USB Serial Device (COM3)`).
   - O Windows 11 reconhece normalmente o Thymio II automaticamente com o driver CDC serial nativo.
   - **Importante:** feche o **Thymio Suite / Aseba Studio** antes de executar os scripts Python, pois apenas um programa pode abrir a porta `COMx` de cada vez.

---

## 3. Testes Seguros de Hardware (Antes da Navegação Autónoma)

> **Não assuma que a comunicação funciona sem validar primeiro passo a passo.**

### Passo A — Testar ligação USB, sensores e LEDs (sem mover motores)
```powershell
python scripts\test_thymio_hardware.py
```
Ou especificando a porta COM manualmente:
```powershell
python scripts\test_thymio_hardware.py --port COM3
```
- Confirme que os 7 valores de `prox` mudam quando aproxima a mão dos sensores frontais.
- Confirme que o LED superior muda de cor (Azul → Verde → Vermelho → Desligado).

### Passo B — Testar motores em segurança (rodas levantadas da mesa)
Levante o Thymio II para que as rodas girem no ar (ou coloque-o num espaço livre no chão) e execute:
```powershell
python scripts\test_thymio_hardware.py --port COM3 --test-motors --motor-speed 80
```
- Escreva `YES` quando pedido. O robô executará um pulso curto para a frente (0.6 s) e uma rotação suave (0.6 s), parando de seguida.

---

## 4. Executar a Navegação Autónoma

### Modo Simulação (sem Thymio físico nem câmara)
```powershell
python main.py --simulate
```
- Em modo `--simulate`, pode clicar numa célula livre da grelha Pygame para inserir um obstáculo dinâmico e testar o replaneamento A\* em tempo real.

### Thymio II Físico (apenas odometria + sensores IR)
```powershell
python main.py --port COM3
```

### Thymio II Físico + Câmara ArUco (Wi-Fi ou webcam USB)
```powershell
python main.py --port COM3 --use-vision --camera-url http://<IP_TELEMOVEL>:4747/video
```
*(Para webcam USB ligada ao Windows, use `--camera-url 0`.)*

### Modo Reativo Isolado (Obstacle Avoidance)
```powershell
python main.py --port COM3 --reactive
```

### Controlos na janela Pygame
- **`Espaço`** (ou botão **Iniciar / Parar Navegação**): inicia ou pára a navegação.
- **`P`**: força replaneamento A\*.
- **`R`** (ou botão **Novo Labirinto**): gera novo labirinto e repõe a odometria.
- **`ESC`**: pára o robô com segurança e fecha a aplicação.
