Building the documentation offline
==================================

Install Pandoc and run ``uv sync --no-default-groups --group docs`` from the
repository root while connected. With networking disabled, build into a new
directory so Matplotlib cannot reuse figures from an earlier build.

.. code-block:: bash

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
    out=$(mktemp -d)
    uv run --offline --no-sync python -m sphinx -E -b html docs "$out/html" >"$out/build.log" 2>&1
    cat "$out/build.log"

On Linux, to check for connection attempts, prefix the Python command after
``--no-sync`` with ``strace -f -e trace=connect,sendto -e inject=connect,sendto:error=ENETUNREACH -o "$out/network.log"``.
This denies those calls in the build and its children. Check that the trace
has no ``AF_INET`` or ``AF_INET6`` connections.

Sphinx can report a plotting error as a warning and still exit successfully.
Check the log for tracebacks and missing references, as in the documentation
validation step in CI. Open ``stubs/okama.Asset.close_monthly.html`` and
``stubs/okama.AssetList.drawdowns.html`` under the HTML output and check the
example code and linked PNGs in ``_images``.

Where the examples get their data
---------------------------------

During the build, ``docs/offline.py`` supplies synthetic responses at the
``API.connect`` boundary. Each example symbol seeds a local NumPy generator
using the CRC32 of its UTF-8 name. Prices compound monthly returns from 100,
inflation uses a scaled series and dividends follow a quarterly schedule.
The histories end in December 2024. The figures illustrate calculations and
do not represent historical performance. Unknown symbols fail the example.

The plot setup seeds Python and NumPy. For Monte Carlo plots that create
their own generator, Sphinx includes the seed in the displayed example
and executes that same code.

Sphinx renders the saved outputs of the four linked notebooks in
``examples/`` with the usual nbsphinx automatic execution policy.
Running notebooks separately or running the examples outside Sphinx still
uses the configured data API.
