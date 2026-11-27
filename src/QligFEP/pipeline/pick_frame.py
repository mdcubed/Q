"""Pick a representative frame of a ligand-bound MD run, as the starting structure for FEP (qpick_frame).

Frames from --start (fraction of the run, default 0.5) on, every --stride-th (default 10), are
aligned on the pocket C-alpha atoms (within 8 A of the ligand in the topology frame). The frame
whose ligand heavy atoms are closest to the mean pose is written as frame.pdb (aligned), and the
ligand RMSD of every scanned frame (to the mean pose and to the first scanned frame) goes to
ligand_rmsd.tsv. A bimodal RMSD means two binding modes: give each its own FEP.

  qpick_frame TOPOLOGY.pdb TRAJECTORY.xtc RESNAME [-o OUTDIR] [--start 0.5] [--stride 10]
  qpick_frame --batch LIST.tsv     # lines: topology trajectory resname outdir [start [stride]]
Desmond virtual sites (name pseu) and hydrogens are excluded from the ligand selection.
"""
import argparse
import os
import sys

import numpy as np  # noqa: E402
import MDAnalysis as mda  # noqa: E402
from MDAnalysis.analysis import align  # noqa: E402


def pick(top, trj, resname, outdir, start, stride):
    os.makedirs(outdir, exist_ok=True)
    u = mda.Universe(top, trj)
    ref = mda.Universe(top)
    ligand_sel = 'resname {} and not name H* pseu'.format(resname)
    pocket = ref.select_atoms('protein and name CA and around 8 ({})'.format(ligand_sel))
    lig = u.select_atoms(ligand_sel)
    if not len(lig) or not len(pocket):
        raise SystemExit('{}: no ligand atoms for resname {} or no pocket C-alpha atoms'
                         .format(top, resname))
    fit = 'id ' + ' '.join(str(i) for i in pocket.ids)
    frames = list(range(int(start * len(u.trajectory)), len(u.trajectory), stride))
    poses, times = [], []
    for i in frames:
        u.trajectory[i]
        align.alignto(u, ref, select=fit)
        poses.append(lig.positions.copy())
        times.append(u.trajectory.time / 1000.0)
    poses = np.array(poses)
    rmsd_mean = np.sqrt(((poses - poses.mean(axis=0)) ** 2).sum(axis=2).mean(axis=1))
    rmsd_first = np.sqrt(((poses - poses[0]) ** 2).sum(axis=2).mean(axis=1))
    with open(os.path.join(outdir, 'ligand_rmsd.tsv'), 'w') as out:
        out.write('frame\ttime_ns\trmsd_to_mean_A\trmsd_to_first_A\n')
        for f, t, a, b in zip(frames, times, rmsd_mean, rmsd_first):
            out.write('{}\t{:.1f}\t{:.2f}\t{:.2f}\n'.format(f, t, a, b))
    best = int(np.argmin(rmsd_mean))
    u.trajectory[frames[best]]
    align.alignto(u, ref, select=fit)
    u.atoms.write(os.path.join(outdir, 'frame.pdb'))
    print('{}: {} frames scanned ({:.0f}-{:.0f} ns); ligand RMSD to mean pose: median {:.2f} A, '
          'max {:.2f} A'.format(trj, len(poses), times[0], times[-1], np.median(rmsd_mean),
                                rmsd_mean.max()))
    print('wrote {}: frame {} at {:.1f} ns, {:.2f} A from the mean pose'.format(
        os.path.join(outdir, 'frame.pdb'), frames[best], times[best], rmsd_mean[best]))


def main(argv=None):
    p = argparse.ArgumentParser(description='Pick the frame of an MD run closest to the mean '
                                            'ligand pose, as the starting structure for FEP.')
    p.add_argument('topology', nargs='?', help='topology PDB (the frame the trajectory belongs to)')
    p.add_argument('trajectory', nargs='?', help='trajectory (XTC, DCD, ...)')
    p.add_argument('resname', nargs='?', help='ligand residue name, e.g. UNK')
    p.add_argument('-o', '--outdir', default='.', help='output folder (default: current)')
    p.add_argument('--start', type=float, default=0.5,
                   help='first frame as a fraction of the run (default 0.5)')
    p.add_argument('--stride', type=int, default=10, help='use every n-th frame (default 10)')
    p.add_argument('--batch', metavar='LIST.tsv',
                   help='one job per line: topology trajectory resname outdir [start [stride]]')
    args = p.parse_args(argv)
    if args.batch:
        for line in open(args.batch):
            f = line.split('#')[0].split()
            if not f:
                continue
            if len(f) < 4:
                raise SystemExit('{}: need topology trajectory resname outdir: {}'
                                 .format(args.batch, line.strip()))
            pick(f[0], f[1], f[2], f[3], float(f[4]) if len(f) > 4 else args.start,
                 int(f[5]) if len(f) > 5 else args.stride)
        return 0
    if not (args.topology and args.trajectory and args.resname):
        p.error('give TOPOLOGY TRAJECTORY RESNAME, or --batch LIST.tsv')
    pick(args.topology, args.trajectory, args.resname, args.outdir, args.start, args.stride)
    return 0


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
