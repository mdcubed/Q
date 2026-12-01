!------------------------------------------------------------------------------!
!  Hydrogen Mass Repartitioning (HMR) module for Q6                            !
!------------------------------------------------------------------------------!
module hmr
  use sizes
  use topo
  use qatom
  implicit none

  private
  public :: hmr_mass, hmr_qatoms, hmr_active, hmr_atom_mass
  public :: apply_hmr, hmr_cleanup

  real(8)              :: hmr_mass = 0.0_8
  logical              :: hmr_qatoms = .false.
  logical              :: hmr_active = .false.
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

  subroutine apply_hmr(natom, iqatom, winv, include_qatoms)
    integer, intent(in)       :: natom
    integer(tiny), intent(in) :: iqatom(:)
    real, intent(inout)       :: winv(:)
    logical, intent(in), optional :: include_qatoms

    logical, allocatable :: h_repartitioned(:)
    integer              :: ib, ia, ja, ih, iheavy
    integer              :: n_repart, n_skipped_q, n_skipped_minmass
    integer              :: alloc_stat
    logical              :: use_qatoms, involves_q
    real(8)              :: m_i0, m_j0, delta_m
    real(8)              :: total_mass_before, total_mass_after

    hmr_active = .false.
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

    allocate(h_repartitioned(max(1, nat_solute)), stat=alloc_stat)
    if (alloc_stat /= 0) then
      write(*,'(a)') '>>> ERROR: apply_hmr: failed to allocate h_repartitioned'
      stop 1
    end if
    h_repartitioned(:) = .false.

    n_repart = 0
    n_skipped_q = 0
    n_skipped_minmass = 0

    do ib = 1, nbonds
      if (bnd(ib)%cod <= 0) cycle
      ia = bnd(ib)%i
      ja = bnd(ib)%j

      ! Skip solvent waters (atoms beyond nat_solute)
      if (ia > nat_solute .or. ja > nat_solute) cycle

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

      if (h_repartitioned(ih)) cycle

      delta_m = hmr_mass - hmr_atom_mass(ih)
      if (delta_m <= 0.0_8) cycle

      ! Guard against heavy-atom mass dropping below 4.0 amu
      if (hmr_atom_mass(iheavy) - delta_m < 4.0_8) then
        n_skipped_minmass = n_skipped_minmass + 1
        cycle
      end if

      hmr_atom_mass(ih) = hmr_mass
      hmr_atom_mass(iheavy) = hmr_atom_mass(iheavy) - delta_m
      h_repartitioned(ih) = .true.
      n_repart = n_repart + 1
    end do

    deallocate(h_repartitioned)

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
      write(*, '(a,i8,a)') 'HMR skipped ', n_skipped_q, &
        ' bonds involving Q-atoms'
    end if
    if (n_skipped_minmass > 0) then
      write(*, '(a,i8,a)') 'HMR skipped ', n_skipped_minmass, &
        ' bonds where heavy-atom mass would drop below 4.0 amu'
    end if
  end subroutine apply_hmr

  subroutine hmr_cleanup()
    if (allocated(hmr_atom_mass)) deallocate(hmr_atom_mass)
    hmr_active = .false.
  end subroutine hmr_cleanup

end module hmr
