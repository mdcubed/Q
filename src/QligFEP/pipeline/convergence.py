"""Per-replicate convergence analysis of finished FEP runs (qfep_convergence).

  qfep_convergence windowed ROOT [options]   windowed QligFEP and QresFEP (needs the raw *.en files)
  qfep_convergence neq ROOT [options]        NEQ2 switching runs

ROOT is a folder holding the legs, usually a staged analysis folder (qfep_workflow --stage, or the one
qfep_analysis builds). `qfep_convergence windowed -h` and `qfep_convergence neq -h` list the options
and flag thresholds.
"""
import sys

USAGE = __doc__.split('\n\n')[1]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ('-h', '--help'):
        print('usage:\n' + USAGE)
        return 0 if argv else 2
    if argv[0] == 'windowed':
        from .windowed_convergence import main as run
    elif argv[0] == 'neq':
        from .neq_convergence import main as run
    else:
        print('qfep_convergence: unknown method {!r} (windowed or neq)\nusage:\n{}'.format(argv[0], USAGE),
              file=sys.stderr)
        return 2
    return run(argv[1:])


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
