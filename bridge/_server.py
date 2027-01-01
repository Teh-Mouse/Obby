from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import numpy as np
app = Flask(__name__)

# Simple Neural Network Policy
class ObbyPolicy(nn.Module):
    def __init__(self, state_dim=11, action_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

# Initialize model (11 state features -&gt; 5 discrete actions)
state_dim = 11 # 3 position + 3 velocity + 5 raycasts
action_dim = 5 # Idle, Forward, Jump-Forward, Left, Right
model = ObbyPolicy(state_dim, action_dim)
model.eval()

# Action Mapping Dictionary
ACTION_SPACE = [
    {"moveX": 0.0, "moveZ": 0.0, "jump": False}, # 0: Idle
    {"moveX": 0.0, "moveZ": -1.0, "jump": False}, # 1: Move Forward
    {"moveX": 0.0, "moveZ": -1.0, "jump": True}, # 2: Jump Forward
    {"moveX": -1.0, "moveZ": 0.0, "jump": False}, # 3: Strafe Left
    {"moveX": 1.0, "moveZ": 0.0, "jump": False}, # 4: Strafe Right
]
                         
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'state' not in data:
        return jsonify({"error": "Invalid payload"}), 400

    # Convert incoming array to PyTorch Tensor
    state_tensor = torch.tensor(data['state'], dtype=torch.float32).unsqueeze(0)
    
    with torch.no_grad():
        q_values = model(state_tensor)  
        action_idx = torch.argmax(q_values, dim=1).item()
    
    return jsonify(ACTION_SPACE[action_idx])

if __name__ == '__main__':
    print("Starting Roblox ML HTTP Bridge on [suspicious link removed]...")
    app.run(host='127.0.0.1', port=5000, debug=False)