"""Command line interface for running a VASP calculation with aiida-vasp."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
from aiida import orm
from aiida.engine import run_get_node
from aiida.manage.configuration import load_profile
from aiida.plugins import CalculationFactory

from aiida_vasp.data.chargedensity import ChargedensityData
from aiida_vasp.data.wavefun import WavefunData
from aiida_vasp.parsers.content_parsers.incar import IncarParser
from aiida_vasp.parsers.content_parsers.kpoints import KpointsParser
from aiida_vasp.parsers.content_parsers.poscar import PoscarParser
from aiida_vasp.parsers.content_parsers.potcar import MultiPotcarIo
from aiida_vasp.utils.export import export_vasp


def _ensure_profile(profile: str | None) -> None:
    """Ensure that an AiiDA profile is loaded."""

    try:
        load_profile(profile)
    except Exception as error:  # pragma: no cover - delegated to aiida-core
        raise click.ClickException(f'Unable to load the requested AiiDA profile: {error}') from error


def _load_incar(incar_path: Path) -> orm.Dict:
    """Parse the INCAR file into an :class:`aiida.orm.Dict`."""

    with incar_path.open('r', encoding='utf8') as handle:
        parser = IncarParser(handler=handle)
    incar = parser.incar
    if incar is None:
        raise click.ClickException('Failed to parse INCAR file.')
    return orm.Dict(dict=incar)


def _load_structure(poscar_path: Path) -> orm.StructureData:
    """Parse the POSCAR file into an :class:`aiida.orm.StructureData`."""

    with poscar_path.open('r', encoding='utf8') as handle:
        parser = PoscarParser(handler=handle)
    structure_dict = parser.structure
    if structure_dict is None:
        raise click.ClickException('Failed to parse POSCAR file.')

    structure = orm.StructureData(cell=structure_dict['unitcell'])
    if comment := structure_dict.get('comment'):
        structure.label = comment
    for site in structure_dict['sites']:
        structure.append_atom(position=site['position'], symbols=[site['symbol']], name=site['kind_name'])
    return structure


def _load_kpoints(kpoints_path: Path, structure: orm.StructureData) -> orm.KpointsData:
    """Parse the KPOINTS file into an :class:`aiida.orm.KpointsData`."""

    with kpoints_path.open('r', encoding='utf8') as handle:
        parser = KpointsParser(handler=handle)
    kpoints_dict = parser.kpoints
    if kpoints_dict is None:
        raise click.ClickException('Failed to parse KPOINTS file.')

    kpoints = orm.KpointsData()
    kpoints.set_cell_from_structure(structure)
    mode = kpoints_dict.get('mode')
    if mode == 'automatic':
        mesh = kpoints_dict.get('divisions')
        offset = kpoints_dict.get('shifts')
        if mesh is None:
            raise click.ClickException('Automatic KPOINTS file is missing mesh divisions.')
        kpoints.set_kpoints_mesh(mesh, offset=offset)
    elif mode == 'explicit':
        points = kpoints_dict.get('points')
        if points is None:
            raise click.ClickException('Explicit KPOINTS file does not define any points.')
        weights = kpoints_dict.get('weights')
        cartesian = bool(kpoints_dict.get('cartesian')) if kpoints_dict.get('cartesian') is not None else False
        kpoints.set_kpoints(points, weights=weights, cartesian=cartesian)
    else:
        raise click.ClickException('Unsupported KPOINTS mode detected. Line-mode is not supported by AiiDA.')
    return kpoints


def _load_potentials(potcar_path: Path, structure: orm.StructureData) -> dict[str, orm.Data]:
    """Parse the POTCAR file into a dictionary compatible with the VASP potential namespace."""

    if not potcar_path.exists():
        raise click.ClickException('POTCAR file is missing.')
    try:
        potcars = MultiPotcarIo.read(potcar_path)
        return potcars.get_potentials_dict(structure)
    except Exception as error:  # pragma: no cover - depends on POTCAR setup
        raise click.ClickException(f'Failed to parse POTCAR: {error}') from error


def _load_settings(settings_path: Path | None) -> orm.Dict | None:
    """Read optional calculation settings from a JSON file."""

    if settings_path is None:
        return None
    try:
        content = json.loads(settings_path.read_text(encoding='utf8'))
    except json.JSONDecodeError as error:
        raise click.ClickException(f'Failed to read settings JSON file: {error}') from error
    return orm.Dict(dict=content)


def _load_optional_file(data_cls: type[orm.Data], file_path: Path, description: str) -> orm.Data | None:
    """Create a :class:`SinglefileData` subclass from a path if the file exists."""

    if not file_path.exists():
        return None
    try:
        return data_cls(str(file_path))
    except Exception as error:  # pragma: no cover - handled by aiida-core data classes
        raise click.ClickException(f'Failed to load {description}: {error}') from error


def _validate_input_directory(directory: Path) -> None:
    """Ensure that the provided directory contains the required VASP input files."""

    required = ['INCAR', 'POSCAR', 'KPOINTS', 'POTCAR']
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise click.ClickException(f'Missing required input files in {directory}: {", ".join(missing)}')


@click.command('run-vasp')
@click.argument('vasp_directory', type=click.Path(exists=True, dir_okay=True, file_okay=False, path_type=Path))
@click.option('--code', 'code_identifier', required=True, help='Identifier of the AiiDA code to use.')
@click.option('--profile', default=None, help='Name of the AiiDA profile to load (defaults to the configured profile).')
@click.option('--num-machines', default=1, show_default=True, type=int, help='Number of machines for the calculation.')
@click.option(
    '--num-mpiprocs-per-machine',
    default=1,
    show_default=True,
    type=int,
    help='MPI tasks per machine for the calculation.',
)
@click.option(
    '--wallclock-seconds',
    default=3600,
    show_default=True,
    type=int,
    help='Maximum wallclock time in seconds for the calculation.',
)
@click.option('--queue', default=None, help='Optional queue name to submit to.')
@click.option('--settings', 'settings_path', type=click.Path(dir_okay=False, path_type=Path), help='JSON file with settings.')
@click.option('--with-mpi/--without-mpi', default=True, show_default=True, help='Run the calculation with MPI enabled.')
@click.option(
    '--clean-workdir/--keep-workdir',
    default=True,
    show_default=True,
    help='Remove the remote work directory after retrieval.',
)
@click.option(
    '--use-chgcar',
    is_flag=True,
    default=False,
    help='Use CHGCAR from the input directory when present.',
)
@click.option(
    '--use-wavecar',
    is_flag=True,
    default=False,
    help='Use WAVECAR from the input directory when present.',
)
@click.option(
    '--export-decompress/--export-no-decompress',
    default=False,
    show_default=True,
    help='Decompress retrieved files before writing them to disk.',
)
@click.option(
    '--export-include-potcar/--export-exclude-potcar',
    default=False,
    show_default=True,
    help='Include POTCAR in the exported outputs.',
)
def run_vasp(  # pylint: disable=too-many-arguments
    vasp_directory: Path,
    code_identifier: str,
    profile: str | None,
    num_machines: int,
    num_mpiprocs_per_machine: int,
    wallclock_seconds: int,
    queue: str | None,
    settings_path: Path | None,
    with_mpi: bool,
    clean_workdir: bool,
    use_chgcar: bool,
    use_wavecar: bool,
    export_decompress: bool,
    export_include_potcar: bool,
) -> None:
    """Run a VASP calculation from a directory and export the results back to it."""

    _ensure_profile(profile)
    _validate_input_directory(vasp_directory)

    structure = _load_structure(vasp_directory / 'POSCAR')
    parameters = _load_incar(vasp_directory / 'INCAR')
    kpoints = _load_kpoints(vasp_directory / 'KPOINTS', structure)
    potentials = _load_potentials(vasp_directory / 'POTCAR', structure)

    chgcar = None
    if use_chgcar:
        chgcar = _load_optional_file(ChargedensityData, vasp_directory / 'CHGCAR', 'CHGCAR')
    wavecar = None
    if use_wavecar:
        wavecar = _load_optional_file(WavefunData, vasp_directory / 'WAVECAR', 'WAVECAR')

    settings = _load_settings(settings_path)

    try:
        code = orm.load_code(code_identifier)
    except Exception as error:  # pragma: no cover - load_code delegates to aiida-core
        raise click.ClickException(f'Unable to load code "{code_identifier}": {error}') from error

    calculation_cls = CalculationFactory('vasp.vasp')
    builder = calculation_cls.get_builder()
    builder.code = code
    builder.structure = structure
    builder.parameters = parameters
    builder.kpoints = kpoints
    for kind, potential in potentials.items():
        builder.potential[kind] = potential
    if chgcar is not None:
        builder.charge_density = chgcar
    if wavecar is not None:
        builder.wavefunctions = wavecar
    if settings is not None:
        builder.settings = settings

    builder.metadata.label = f'vasp-cli:{vasp_directory.name}'
    builder.metadata.description = f'CLI run for VASP directory {vasp_directory}'
    builder.metadata.options.resources = {
        'num_machines': num_machines,
        'num_mpiprocs_per_machine': num_mpiprocs_per_machine,
    }
    builder.metadata.options.max_wallclock_seconds = wallclock_seconds
    builder.metadata.options.clean_workdir = clean_workdir
    builder.metadata.options.withmpi = with_mpi
    if queue:
        builder.metadata.options.queue_name = queue

    click.echo('Submitting VASP calculation through aiida-vasp...')
    results, node = run_get_node(builder)
    click.echo(f'Calculation completed with process state {node.process_state} and exit status {node.exit_status}.')

    export_vasp(node, vasp_directory, decompress=export_decompress, include_potcar=export_include_potcar)
    click.echo(f'Retrieved data exported to {vasp_directory}.')

    # Provide a small summary of key outputs when available
    misc: Any | None = results.get('misc')
    if isinstance(misc, orm.Dict):
        click.echo('Key output parameters:')
        summary = misc.get_dict()
        for key in sorted(summary):
            click.echo(f'  - {key}: {summary[key]}')

    if node.is_finished_ok:
        raise SystemExit(0)
    raise SystemExit(node.exit_status or 1)


__all__ = ['run_vasp']

