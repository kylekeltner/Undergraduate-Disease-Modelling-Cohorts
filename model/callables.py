#IMPORTS
import sympy as sp
import math

'''
    FUNCTION FOR CALCULATING r_0
    - Takes intput of type float from a set of dynamic parameters
    - Returns value of type float for r_0
'''

def reproductive_number( dyn_lambda_c: float, dyn_alpha_i: float, dyn_alpha_c: float, dyn_beta: float, dyn_lambda_p: float, dyn_S_pn: float, dyn_S_pc: float, dyn_lambda_i: float, dyn_S_i: float ) -> float:
    r_0 = ( dyn_lambda_c + ( dyn_beta * ( dyn_lambda_i / dyn_S_i ) * ( dyn_lambda_p / ( dyn_beta * ( dyn_lambda_i / dyn_S_i ) ) ) ) ) / ( ( dyn_alpha_i * ( dyn_lambda_i / dyn_S_i ) ) + dyn_S_pc )
    return r_0

'''
    FUNCTION FOR CALCULATING PARAMETER SENSITIVITIES TO r_0
    - Takes intput of type list for both dynamic parameter names and parameters, and a type float for r_0
    - Returns value of type dict for sensitivities of each parameter to r_0
'''

def r_0_sensitivity_analysis( dyn_params_names: list, dyn_params: list, r_0: float ) -> dict:
    symbol_list = [ ]
    for i in dyn_params_names:
        symbol_list.append( sp.Symbol( str( i ) ) )
    r_0_symbol = ( sp.Symbol( 'dyn_lambda_c' ) + ( sp.Symbol( 'dyn_beta' ) * ( sp.Symbol( 'dyn_lambda_i' ) / sp.Symbol( 'dyn_S_i' ) ) * ( sp.Symbol( 'dyn_lambda_p' ) / ( sp.Symbol( 'dyn_beta' ) * ( sp.Symbol( 'dyn_lambda_i' ) / sp.Symbol( 'dyn_S_i' ) ) ) ) ) ) / ( ( sp.Symbol( 'dyn_alpha_i' ) * ( sp.Symbol( 'dyn_lambda_i' ) / sp.Symbol( 'dyn_S_i' ) ) ) + sp.Symbol( 'dyn_S_pc' ) )

    sensitivities = { }
    for i in range( len( symbol_list ) ):
        sensitivities[ dyn_params_names[ i ] ] = ( dyn_params[ i ] / r_0 ) * ( ( sp.diff( r_0_symbol, symbol_list[ i ] ) ).subs( { symbol_list[ j ]: dyn_params[ j ] for j in range( len( symbol_list ) ) } ) )

    maximum_sensitivity = max( abs( float( sensitivity ) ) for sensitivity in sensitivities.values( ) )
    if maximum_sensitivity == 0:
        return { parameter_name: 0.0 for parameter_name in sensitivities }

    return {
        parameter_name: float( sensitivity ) / maximum_sensitivity
        for parameter_name, sensitivity in sensitivities.items( )
    }