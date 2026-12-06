"""Dedicated read-only API runner; never import B.3 serving/engine installers."""
import asyncio,os

EXTENSION='demoncat.runtime.vllm_ascend.worker_extension.v11_survey_extension.V11SurveyExtension'


def validate(args):
    if args.host!='127.0.0.1' or args.worker_extension_cls!=EXTENSION:
        raise ValueError('V11_READONLY_DEDICATED_EXTENSION_REQUIRED')
    if args.tensor_parallel_size!=2 or getattr(args,'enable_expert_parallel',False):
        raise ValueError('V11_CURRENT_SURVEY_TP2_EP_OFF_REQUIRED')


def install(api):
    from fastapi import APIRouter,Request
    from fastapi.responses import JSONResponse
    original=api.build_app
    def build_app(*args,**kwargs):
        app=original(*args,**kwargs);lock=asyncio.Lock();router=APIRouter()
        @router.get('/v11/survey')
        async def survey(request:Request):
            from fault_injection.b3.survey import combine
            async with lock:
                reports=await request.app.state.engine_client.collective_rpc('dcat_v11_survey')
                result=combine(reports,[0,1])
                return JSONResponse(result,status_code=200 if result['status']=='READONLY_COMPLETE' else 409)
        app.include_router(router)
        return app
    api.build_app=build_app


def main():
    import uvloop
    from vllm.entrypoints.openai import api_server
    api_server.cli_env_setup()
    parser=api_server.make_arg_parser(api_server.FlexibleArgumentParser(description='V1.1 read-only survey'))
    args=parser.parse_args();validate(args);api_server.validate_parsed_serve_args(args);install(api_server)
    uvloop.run(api_server.run_server(args))


if __name__=='__main__':main()
