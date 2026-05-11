import json
import os

log_path = r"C:\Users\Hp\.gemini\antigravity\brain\3a42a23f-fdc5-4b7e-89f9-485093913e73\.system_generated\logs\overview.txt"
output_path = "restored_code.py"

with open(log_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Line 159 is index 158
target_line = lines[158]
data = json.loads(target_line)

# The code is in tool_calls[0]['args']['CodeContent']
code = data['tool_calls'][0]['args']['CodeContent']

# It might be double-quoted or have literal \n
# json.loads already handles the escape sequences if it's a valid JSON string
# but let's check if it's a string inside the args

with open(output_path, 'w', encoding='utf-8') as f:
    f.write(code)

print(f"Successfully extracted code to {output_path}")
