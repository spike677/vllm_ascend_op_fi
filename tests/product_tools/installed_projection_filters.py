"""Replay the installed dedicated selector up to, but never into, a transaction."""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


async def audit(scope_table):
    from dcatpfi_tools import service_dedicated as svc
    from fault_injection.b3.service_catalogue import CONTRACTS

    rows = []
    for w in scope_table['windows']:
        task = w['protocol']
        weight = {p['entries'][0]['target_filter']['layers'] for p in w['pairs']
                  if task == 'q4-dp-persistent' and p['contract']['mode'] == 'weight'}
        assert len(weight) == int(task == 'q4-dp-persistent')
        with patch.dict(os.environ, DCAT_DEDICATED_TASK=task,
                        DCAT_DP_WEIGHT_LAYERS=next(iter(weight), '')):
            assert svc.producers() and not svc.rehearsal()
            ctx = SimpleNamespace(rehearsal=False, producers=True, grouped=svc.grouped(),
                routed_inputs=svc.ep_inputs(), weight_layers=svc.dp_layers(),
                replicated_snapshots=svc.dp_persistent() or svc.dp_scales(),
                replicated_queries=svc.dp_queries(), ep_layers=svc.ep_layers(),
                ep_temporary=svc.ep_packets(), ep_snapshots=svc.ep_w13(),
                v41=svc.v41_queries())
            for item in w['pairs']:
                name = item['contract']['name']
                assert CONTRACTS[name].mode == item['contract']['mode']
                a, b = item['entries']
                fields = a.get('target_filter', w['selection'])
                assert fields and fields == b.get('target_filter', w['selection'])
                sent = dict(name=name, owner='offline-scope-review')
                # Exercise the actual product scope guard. Only the downstream
                # transaction is replaced so it can never reach live Workers.
                trap = AsyncMock(return_value={'intercepted': True})
                codes = []
                with patch.object(svc.Controller, 'command', trap):
                    cases = ({}, dict(target_filter={}), dict(target_filter={'module_glob': '*'}),
                             dict(target_filter=dict(fields, module_glob='__other__')),
                             dict(target_filter=dict(fields, layers='99999')))
                    for fields_in in cases:
                        result = await svc.PairedControl.command(ctx, 'enable', {**sent, **fields_in})
                        trap.assert_not_called()
                        assert (result['state_unchanged'] is True and result['required_filter'] == fields
                                and result['code'].startswith('EXPLICIT_')), (task, name, result)
                        codes.append(result['code'])
                    assert len(set(codes)) == 1
                    ok = await svc.PairedControl.command(ctx, 'enable', dict(sent, target_filter=fields))
                    assert ok == {'intercepted': True}, (task, name, ok)
                    trap.assert_awaited_once()
                rows.append(dict(protocol=task, source=w['source'], public=item['contract']['public'],
                                 selected=fields, rejected=len(cases), reason=codes[0]))
    return dict(rows=rows, cases=sum(x['rejected'] for x in rows), accepted_scope_only=len(rows),
                devices_used=False, transaction_executed=False, qualification_granted=False)


def run(scope_table):
    return asyncio.run(audit(scope_table))
