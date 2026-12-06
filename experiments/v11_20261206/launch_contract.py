"""Reject split control endpoints before allocating devices or loading a model."""
import re


def validate(args,script,port,name,mode='acceptance'):
    env={}
    for i,value in enumerate(args[:-1]):
        if value in ('-e','--env'):
            key,sep,content=args[i+1].partition('=')
            if not sep or key in env:raise ValueError('EXPLICIT_UNIQUE_DOCKER_ENV_REQUIRED')
            env[key]=content
    if env.get('DCAT_B3_URL')!=f'http://127.0.0.1:{port}':raise ValueError('DCAT_EXEC_CONTROL_URL_MISMATCH')
    if args[args.index('--name')+1]!=name:raise ValueError('CONTAINER_NAME_MISMATCH')
    ports=re.findall(r'--port\s+(\d+)',script)
    configured=re.findall(r'DCAT_B3_PORT=(\d+)',script)
    if ports!=[str(port)] or configured!=[str(port)]:raise ValueError('SERVICE_PORT_MISMATCH')
    if mode=='acceptance':
        if 'DCAT_B3_MODE=acceptance' not in script or 'DCAT_B3_ACCEPTANCE_AUTHORITY=evidence-only' not in script:
            raise ValueError('ACCEPTANCE_STARTUP_REQUIRED')
    elif mode=='daily':
        if 'DCAT_B3_MODE=daily' not in script or 'DCAT_B3_MODE=acceptance' in script or 'DCAT_B3_ACCEPTANCE_AUTHORITY=' in script:
            raise ValueError('DAILY_STARTUP_REQUIRED')
    else:raise ValueError('WINDOW_MODE_REQUIRED')
    return dict(status='PASSED',container=name,port=port,exec_control_url=env['DCAT_B3_URL'],mode=mode)
