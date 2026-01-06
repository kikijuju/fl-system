#!/bin/bash
set -e

case "$ROLE" in
  server) python server_run.py ;;
  client) python client.py ;;
  *)
    echo "ERROR: ROLE must be 'server' or 'client' (got: '$ROLE')"
    exit 1
    ;;
esac
