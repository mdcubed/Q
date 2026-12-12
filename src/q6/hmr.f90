!------------------------------------------------------------------------------!
!  Hydrogen Mass Repartitioning (HMR) module for Q6                            !
!------------------------------------------------------------------------------!
module hmr
  use sizes
  use topo
  use qatom
  implicit none

  private
  public :: hmr_mass, hmr_qatoms, hmr_active, hmr_atom_mass, hmr_skipped_q
  public :: apply_hmr, hmr_cleanup

  real(8), parameter   :: HMR_MIN_HEAVY_MASS = 4.0_8

  real(8)              :: hmr_mass = 0.0_8
  logical              :: hmr_qatoms = .false.
  logical              :: hmr_active = .false.
  integer              :: hmr_skipped_q = 0
  real(8), allocatable :: hmr_atom_mass(:)

contains

  pure logical function is_redefined_qbond(ia, ja) result(found)
    integer, intent(in) :: ia, ja
    integer :: k
    found = .false.
    do k = 1, nqbond
      if ((qbnd(k)%i == ia .and. qbnd(k)%j == ja) .or. &
          (qbnd(k)%i == ja .and. qbnd(k)%j == ia)) then
        found = .true.
        return
      end if
    end do
  end function is_redefined_qbond

  subroutine apply_hmr(natom, iqatom, winv, include_qatoms, stepsize_fs, frozen_excl)
    integer, intent(in)       :: natom
    integer(tiny), intent(in) :: iqatom(:)
    real, intent(inout)       :: winv(:)
    logical, intent(in), optional :: include_qatoms
    real(8), intent(in), optional :: stepsize_fs
    logical, intent(in), optional :: frozen_excl(:)

    logical, allocatable :: h_assigned(:), heavy_capped(:)
    integer, allocatable :: heavy_nh(:), elig_h(:), elig_heavy(:)
    real(8), allocatable :: heavy_req_delta(:), heavy_cap_delta(:)
    integer              :: ib, i, k, ia, ja, ih, iheavy
    integer              :: n_elig, n_repart, n_skipped_q
    integer              :: n_capped_heavy, n_capped_bonds
    integer              :: n_skipped_heavy, n_skipped_minmass
    integer              :: alloc_stat, nsol_alloc, nbnd_alloc
    logical              :: use_qatoms, involves_q
    real(8)              :: m_i0, m_j0, m_h0, delta_m, actual_delta, avail
    real(8)              :: min_eff_hmass, max_eff_hmass
    real(8)              :: total_mass_before, total_mass_after

    hmr_active = .false.
    hmr_skipped_q = 0
    if (hmr_mass <= 0.0_8) return
    use_qatoms = hmr_qatoms
    if (present(include_qatoms)) use_qatoms = include_qatoms

    if (allocated(hmr_atom_mass)) deallocate(hmr_atom_mass)
    allocate(hmr_atom_mass(natom), stat=alloc_stat)
    if (alloc_stat /= 0) then
      write(*,'(a)') '>>> ERROR: apply_hmr: failed to allocate hmr_atom_mass'
      stop 1
    end if

    hmr_atom_mass(1:natom) = iaclib(iac(1:natom))%mass
    total_mass_before = sum(hmr_atom_mass(1:nat_solute))

    nsol_alloc = max(1, nat_solute)
    nbnd_alloc = max(1, nbonds)
    allocate(h_assigned(nsol_alloc), heavy_capped(nsol_alloc), &
             heavy_nh(nsol_alloc), heavy_req_delta(nsol_alloc), &
             heavy_cap_delta(nsol_alloc), &
             elig_h(nbnd_alloc), elig_heavy(nbnd_alloc), stat=alloc_stat)
    if (alloc_stat /= 0) then
      write(*,'(a)') '>>> ERROR: apply_hmr: failed to allocate work arrays'
      stop 1
    end if
    h_assigned(:) = .false.
    heavy_capped(:) = .false.
    heavy_nh(:) = 0
    heavy_req_delta(:) = 0.0_8
    heavy_cap_delta(:) = 0.0_8
    elig_h(:) = 0
    elig_heavy(:) = 0

    n_elig = 0
    n_skipped_q = 0

    ! Pass 1: collect all eligible solute X-H bonds in topology bond order
    ! and accumulate per-heavy-atom H count and total requested mass transfer.
    do ib = 1, nbonds
      if (bnd(ib)%cod <= 0) cycle
      ia = bnd(ib)%i
      ja = bnd(ib)%j

      ! Skip solvent waters (atoms beyond nat_solute)
      if (ia > nat_solute .or. ja > nat_solute) cycle
      if (present(frozen_excl)) then
        if (frozen_excl(ia) .or. frozen_excl(ja)) cycle
      end if

      involves_q = .false.
      if (nqat > 0) then
        involves_q = (iqatom(ia) /= 0 .or. iqatom(ja) /= 0)
      end if

      if (involves_q) then
        if (.not. use_qatoms) then
          n_skipped_q = n_skipped_q + 1
          cycle
        end if
        if (is_redefined_qbond(ia, ja)) then
          n_skipped_q = n_skipped_q + 1
          cycle
        end if
      end if

      m_i0 = iaclib(iac(ia))%mass
      m_j0 = iaclib(iac(ja))%mass
      ! Skip zero-mass / DUM atoms unconditionally
      if (m_i0 <= 0.0_8 .or. m_j0 <= 0.0_8) cycle

      if (involves_q) then
        if (m_i0 < 3.0_8 .and. m_j0 >= 8.0_8) then
          ih = ia
          iheavy = ja
        else if (m_j0 < 3.0_8 .and. m_i0 >= 8.0_8) then
          ih = ja
          iheavy = ia
        else
          cycle
        end if
      else
        if (m_i0 < 2.0_8 .and. m_j0 > 2.0_8) then
          ih = ia
          iheavy = ja
        else if (m_j0 < 2.0_8 .and. m_i0 > 2.0_8) then
          ih = ja
          iheavy = ia
        else
          cycle
        end if
      end if

      if (h_assigned(ih)) cycle

      delta_m = hmr_mass - hmr_atom_mass(ih)
      if (delta_m <= 0.0_8) cycle

      h_assigned(ih) = .true.
      n_elig = n_elig + 1
      elig_h(n_elig) = ih
      elig_heavy(n_elig) = iheavy
      heavy_nh(iheavy) = heavy_nh(iheavy) + 1
      heavy_req_delta(iheavy) = heavy_req_delta(iheavy) + delta_m
    end do

    ! Pass 2: decide per heavy atom whether the 4.0 amu floor caps transfer,
    ! computing a uniform per-H cap (m_heavy - 4.0) / n_H when capped.
    n_capped_heavy = 0
    n_capped_bonds = 0
    n_skipped_heavy = 0
    n_skipped_minmass = 0

    do i = 1, nat_solute
      if (heavy_nh(i) <= 0) cycle
      if (hmr_atom_mass(i) - heavy_req_delta(i) < HMR_MIN_HEAVY_MASS) then
        heavy_capped(i) = .true.
        avail = hmr_atom_mass(i) - HMR_MIN_HEAVY_MASS
        if (avail <= 0.0_8) then
          heavy_cap_delta(i) = 0.0_8
          n_skipped_heavy = n_skipped_heavy + 1
          n_skipped_minmass = n_skipped_minmass + heavy_nh(i)
        else
          heavy_cap_delta(i) = avail / real(heavy_nh(i), 8)
          n_capped_heavy = n_capped_heavy + 1
          n_capped_bonds = n_capped_bonds + heavy_nh(i)
        end if
      end if
    end do

    ! Pass 3: apply mass repartitioning in bond order.
    ! Uncapped heavy atoms perform the exact same operations as sequential HMR
    ! for bitwise parity; capped heavy atoms distribute mass uniformly across
    ! all eligible hydrogens without dropping below HMR_MIN_HEAVY_MASS.
    n_repart = 0
    min_eff_hmass = huge(1.0_8)
    max_eff_hmass = 0.0_8

    do k = 1, n_elig
      ih = elig_h(k)
      iheavy = elig_heavy(k)
      if (.not. heavy_capped(iheavy)) then
        delta_m = hmr_mass - hmr_atom_mass(ih)
        hmr_atom_mass(ih) = hmr_mass
        hmr_atom_mass(iheavy) = hmr_atom_mass(iheavy) - delta_m
        n_repart = n_repart + 1
      else
        if (heavy_cap_delta(iheavy) <= 0.0_8) cycle
        m_h0 = hmr_atom_mass(ih)
        delta_m = min(hmr_mass - m_h0, heavy_cap_delta(iheavy))
        if (delta_m <= 0.0_8) cycle
        hmr_atom_mass(ih) = m_h0 + delta_m
        actual_delta = hmr_atom_mass(ih) - m_h0
        hmr_atom_mass(iheavy) = hmr_atom_mass(iheavy) - actual_delta
        n_repart = n_repart + 1
        if (hmr_atom_mass(ih) < min_eff_hmass) min_eff_hmass = hmr_atom_mass(ih)
        if (hmr_atom_mass(ih) > max_eff_hmass) max_eff_hmass = hmr_atom_mass(ih)
      end if
    end do

    ! Guard against 1-ULP floating-point drift below 4.0 amu on capped heavy atoms
    do i = 1, nat_solute
      if (heavy_capped(i) .and. heavy_cap_delta(i) > 0.0_8) then
        if (hmr_atom_mass(i) < HMR_MIN_HEAVY_MASS) then
          hmr_atom_mass(i) = HMR_MIN_HEAVY_MASS
        end if
      end if
    end do

    deallocate(h_assigned, heavy_capped, heavy_nh, heavy_req_delta, &
               heavy_cap_delta, elig_h, elig_heavy)

    if (n_repart > 0) then
      winv(1:nat_solute) = real(1.0_8 / hmr_atom_mass(1:nat_solute))
      hmr_active = .true.
    end if

    total_mass_after = sum(hmr_atom_mass(1:nat_solute))

    write(*, '(a,i8,a,f8.4,a)') 'HMR applied to ', n_repart, &
      ' solute H-bonds (target H mass = ', hmr_mass, ' amu)'
    write(*, '(a,f14.4,a,f14.4,a)') 'HMR solute total mass: before = ', &
      total_mass_before, ' amu, after = ', total_mass_after, ' amu'
    if (n_skipped_q > 0) then
      hmr_skipped_q = n_skipped_q
      write(*, '(a,i8,a)') 'HMR skipped ', n_skipped_q, &
        ' bonds involving Q-atoms'
      if (present(stepsize_fs)) then
        if (stepsize_fs >= 4.0_8 .and. .not. use_qatoms) then
          write(*, '(a,f6.2,a,i0,a)') 'WARNING: stepsize >= 4.0 fs (', stepsize_fs, &
            ' fs) with ', n_skipped_q, &
            ' Q-atom bond(s) skipped by HMR (hmr_qatoms off); light Q-atom hydrogens may become unstable or lose equipartition at >= 4 fs.'
        end if
      end if
    end if
    if (n_capped_heavy > 0) then
      if (abs(max_eff_hmass - min_eff_hmass) < 1.0e-6_8) then
        write(*, '(a,i8,a,i8,a,f8.4,a)') 'HMR capped ', n_capped_heavy, &
          ' heavy atoms (', n_capped_bonds, &
          ' bonds where heavy-atom mass would drop below 4.0 amu; effective H mass = ', &
          min_eff_hmass, ' amu)'
      else
        write(*, '(a,i8,a,i8,a,f8.4,a,f8.4,a)') 'HMR capped ', n_capped_heavy, &
          ' heavy atoms (', n_capped_bonds, &
          ' bonds where heavy-atom mass would drop below 4.0 amu; effective H mass = ', &
          min_eff_hmass, ' .. ', max_eff_hmass, ' amu)'
      end if
    end if
    if (n_skipped_minmass > 0) then
      write(*, '(a,i8,a,i8,a)') 'HMR skipped ', n_skipped_minmass, &
        ' bonds on ', n_skipped_heavy, &
        ' heavy atoms where heavy-atom mass would drop below 4.0 amu (mass <= 4.0 amu)'
    end if
  end subroutine apply_hmr

  subroutine hmr_cleanup()
    if (allocated(hmr_atom_mass)) deallocate(hmr_atom_mass)
    hmr_active = .false.
    hmr_skipped_q = 0
  end subroutine hmr_cleanup

end module hmr
