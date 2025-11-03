import numpy as np
import traceback
print('numpy', np.__version__)
print('has_dtypes', hasattr(np, 'dtypes'))
try:
    print('np.dtypes:', np.dtypes)
except Exception as e:
    print('error', type(e).__name__, e)
    traceback.print_exc()
