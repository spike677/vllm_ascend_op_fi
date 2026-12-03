"""Existing qualified mechanisms only; host growth and clean verification."""
PERSISTENT_GROWTH=['external.row2_faulty_requant','external.row12_lm_head_weight','external.row21_param_perturb','external.row40_in_block']
def names(scenario):
    base=['18.api_half','external.row14_int8_token_post']
    return base+['external.module_input_gain','18.variance_under4']+PERSISTENT_GROWTH if scenario=='normal' else base
def socket_names(names):
    known={'18.api_half':'product-18.sock','18.variance_under4':'product-18-under4.sock','external.row14_int8_token_post':'product-14.sock','external.module_input_gain':'product-7.sock'}
    return {name:known.get(name,'product-growth-'+str(i)+'.sock') for i,name in enumerate(names)}
