"""Use on a private deployment-created Unix socket; never trust JSON identity."""
import json
import socket
import struct
from .cli import SCHEMA,LIMIT
from .host import MeasurementFailure


def serve_connection(connection, session):
    peer=connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,struct.calcsize('3i'))
    pid,uid,gid=struct.unpack('3i',peer)
    principal=dict(pid=pid,uid=uid,gid=gid)
    try:
        request=bytearray()
        while not request.endswith(b'\n'):
            chunk=connection.recv(4096)
            if not chunk or len(request)+len(chunk)>4096:raise ValueError('EFFECT_REQUEST_BUDGET_OR_TRUNCATION')
            request.extend(chunk)
        value=json.loads(request)
        if (set(value)!={'schema','action','mechanism','suite'} or value['schema']!=SCHEMA
                or value['action'] not in ('baseline','measure','report') or type(value['mechanism']) is not str):
            raise ValueError('EFFECT_REQUEST_SCHEMA_INVALID')
        result=session.command(value['action'],value['mechanism'],principal=principal,suite=value['suite'])
        response=dict(schema=SCHEMA,exit_code=0,result=result)
    except MeasurementFailure as error:
        response=dict(schema=SCHEMA,exit_code=5,error=error.report)
    except (ValueError,PermissionError) as error:
        response=dict(schema=SCHEMA,exit_code=4,error=dict(type=type(error).__name__,reason=str(error)))
    except Exception as error:
        response=dict(schema=SCHEMA,exit_code=5,error=dict(type=type(error).__name__,reason=str(error)))
    raw=json.dumps(response,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()+b'\n'
    if len(raw)>LIMIT:
        raw=json.dumps(dict(schema=SCHEMA,exit_code=5,error='EFFECT_RESPONSE_BUDGET_EXCEEDED')).encode()+b'\n'
    connection.sendall(raw)
