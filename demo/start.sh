#!/bin/bash
# Start DMD2 Demo Server

cd /home/ec2-user/DMD2
source .env 2>/dev/null || export $(cat .env | xargs)

echo "================================"
echo "  DMD2 Demo Server"
echo "================================"
echo ""

# Kill any existing server
pkill -f "demo/server.py" 2>/dev/null

echo "Loading dataset (2.6GB, ~40 seconds)..."
echo ""

python3 -c "
import uvicorn
import sys
sys.path.insert(0, '.')

from demo.server import app, get_dataset

print('Loading dataset...')
get_dataset()
print('Dataset loaded!')
print('')
print('Server starting on http://0.0.0.0:8000')
print('')
print('Access options:')
print('  1. SSH tunnel: ssh -L 8000:localhost:8000 ec2-user@YOUR_EC2_IP')
print('     Then open: http://localhost:8000')
print('')
print('  2. Direct (if port 8000 is open): http://YOUR_EC2_PUBLIC_IP:8000')
print('')
print('Press Ctrl+C to stop')
print('')

uvicorn.run(app, host='0.0.0.0', port=8000, log_level='info')
"
