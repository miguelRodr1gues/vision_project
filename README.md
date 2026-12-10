# Autonomous Maze Navigation using Thymio II

Projeto de navegação autónoma de um robô físico **Thymio II** num labirinto virtual 2D com localização por **visão computacional (ArUco + homografia)**, deteção de obstáculos reais por **sensores infravermelhos (IR)**, atualização dinâmica do mapa e **replaneamento automático com A\*** — em **Python nativo para Windows 11**, sem ROS 2.

---

## Arquitetura Modular

```text
vision_project/
├── config/
│   ├── thymio_params.yaml          # Ganhos dos motores e parâmetros de odometria
│   ├── navigation_params.yaml      # Dimensões do labirinto, limiares IR e controlador PID
│   └── vision_params.yaml          # Parâmetros da câmara e marcadores ArUco
├── maps/aruco_markers/             # Marcadores ArUco (IDs 0–3 cantos + ID 10 Thymio)
├── scripts/
│   └── test_thymio_hardware.py     # Teste seguro de ligação USB, sensores, LEDs e motores
├── thymio_maze/
│   ├── config_loader.py            # Carregador de configurações YAML
│   ├── robot/
│   │   ├── thymio_driver.py        # Comunicação direta USB com o Thymio II (thymiodirect)
│   │   └── odometry.py             # Odometria diferencial e fusão opcional com visão
│   ├── navigation/
│   │   ├── mapping.py              # Gerador de labirintos DFS e mapa dinâmico (MazeMap)
│   │   ├── path_planning.py        # Algoritmo A* com heurística de Manhattan
│   │   ├── obstacle_manager.py     # Projeção dos sensores IR frontais para células do mapa
│   │   ├── navigation.py           # Controlador PID, centragem nas células, LEDs e replaneamento
│   │   ├── vision_localization.py  # Homografia ArUco (4 cantos + marcador do robô)
│   │   └── generate_aruco_markers.py
│   └── visualization/
│       ├── state_bridge.py         # Ponte thread-safe entre controlador e Pygame
│       └── pygame_visualizer.py    # Interface gráfica em tempo real (mapa, rota e trajetória)
├── main.py                         # Ponto de entrada principal
└── requirements.txt
```

### Fluxo de Funcionamento
1. **Perceção (`vision_localization.py`):** A câmara aérea deteta os 4 marcadores ArUco dos cantos (`IDs 0, 1, 2, 3`), calcula a homografia para o referencial do labirinto e estima a pose `(x, y, θ)` do Thymio (`ID 10`). Por segurança, o robô **só se move quando os 5 marcadores estão visíveis em simultâneo**; caso falte algum, pára imediatamente.
2. **Planeamento (`mapping.py` + `path_planning.py`):** Gera o labirinto virtual 2D e calcula a rota ótima do início (laranja) ao destino (roxo) com **A\***.
3. **Navegação e Obstáculos (`navigation.py` + `obstacle_manager.py`):** Segue a rota centrada nas células com controlo **PID**. Ao detetar um objeto real à frente (~2 cm) pelos sensores IR, marca a célula como obstáculo no mapa virtual e recalcula automaticamente uma rota alternativa com A\*.
4. **Feedback Visual e LEDs (`pygame_visualizer.py` + `thymio_driver.py`):**
   - **Azul fixo:** navegação normal
   - **Vermelho fixo:** obstáculo detetado / bloqueado
   - **Amarelo a piscar:** a recalcular nova rota
   - **Verde a piscar (3 s):** destino alcançado

---

## 1. Instalação (Windows 11)

1. Instale **Python 3.10–3.13** a partir de https://www.python.org/downloads/ (marque **"Add Python to PATH"**).
2. No **PowerShell**, dentro da pasta do projeto, crie e ative o ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Preparação do Hardware (Thymio II + Câmara ArUco)

1. **Ligar o Thymio II:** mantenha o botão central premido até acender e conecte-o ao PC por cabo USB (ou dongle wireless USB).
   - **Importante:** feche o **Thymio Suite / Aseba Studio** antes de executar o Python, pois apenas um programa pode abrir a porta `COMx` de cada vez.
   - No **Gestor de Dispositivos** → **Portas (COM e LPT)**, pode confirmar a porta atribuída (ex.: `COM3`).
2. **Marcadores ArUco:** imprima `maps/aruco_markers/aruco_sheet.png`:
   - Coloque os marcadores **ID 0, 1, 2 e 3** nos 4 cantos exteriores da área do labirinto.
   - Coloque o marcador **ID 10** no topo do Thymio II com a seta vermelha a apontar para a frente do robô.
3. **Câmara aérea:** posicione a câmara (telemóvel via DroidCam / IP Webcam ou webcam USB) por cima do labirinto de forma a enquadrar sempre os 4 marcadores dos cantos e o robô.

### Teste Rápido de Hardware (Opcional)
Para validar a ligação USB, sensores IR e LEDs antes de correr o labirinto:
```powershell
python scripts\test_thymio_hardware.py --port COM3
```
---

## 3. Executar o Projeto (Thymio II Físico + Câmara)

```powershell
python main.py --camera-url http://<IP_TELEMOVEL>:4747/video --no-odometry
```

### Controlos na Janela Pygame
- **`Espaço`** (ou botão **Iniciar / Parar Navegação**): inicia ou pára a navegação.
- **`P`**: força replaneamento A\*.
- **`R`** (ou botão **Novo Labirinto**): gera um novo labirinto.
- **`ESC`**: pára o Thymio II em segurança e fecha a aplicação.
