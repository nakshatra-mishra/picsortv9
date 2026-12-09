"""PIC_SORT (SmartSort 1.6): local photo intelligence and reversible library management.

Run app.py for the desktop interface. This module never deletes input photographs.
Models load lazily. Optional native Florence-2 captioning uses Transformers 4.57.3.

Portable layout (nothing here depends on a user name or a fixed drive):
    <app folder>/app.py, engine.py      the program (or PIC_SORT.exe when built)
    <app folder>/settings.json          user settings, album names, people, thresholds
    <app folder>/models/                AI model weights (optional; see BUILD.md)
    data folder                         database, logs, backups; default %LOCALAPPDATA%/PIC_SORT,
                                        or the "data_folder" entry in settings.json
"""
from __future__ import annotations

import hashlib
import base64
import copy
import io
import importlib.metadata
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import stat
import tempfile
import threading
import time
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, closing

import numpy as np
from PIL import Image, ImageOps, features as PillowFeatures

VERSION = "1.6"
APP_NAME = "PIC_SORT"
SETTINGS_FILE = "settings.json"
NEW_PEOPLE_MIN_PHOTOS = 2
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif")
CATEGORIES_FILE = "categories.json"
UNCATEGORIZED = "Uncategorized (Others)"
MAX_SCAN_IMAGES = 5000
MAX_CLUSTER_IMAGES = 5000
MIN_FAMILY_REFERENCES = 2
MAX_FAMILY_REFERENCES = 24
FACE_THRESHOLD = 0.50
FACE_MARGIN = 0.08
FAMILY_FOLDER = "Family"

# These exact OpenCV Zoo weights are checked before they are loaded.
FACE_MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "directory": "face_detection_yunet",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size": 232589,
    },
    "face_recognition_sface_2021dec.onnx": {
        "directory": "face_recognition_sface",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "size": 38696353,
    },
}

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False


try:
    AVIF_AVAILABLE = ('avif' in PillowFeatures.get_supported_modules()
                      and bool(PillowFeatures.check_module('avif')))
except (AttributeError, ValueError, ImportError):
    AVIF_AVAILABLE = False


def open_rgb(path):
    """Return a detached, EXIF-oriented RGB image; the caller closes the result."""
    if Path(path).suffix.lower() in (".heic", ".heif") and not HEIF_AVAILABLE:
        raise RuntimeError("HEIC/HEIF needs pillow-heif. Run: python -m pip install pillow-heif")
    if Path(path).suffix.lower() == '.avif' and not AVIF_AVAILABLE:
        if getattr(sys, 'frozen', False):
            raise RuntimeError('AVIF decoding is missing from this application installation. Repair or update SmartSort.')
        raise RuntimeError('AVIF needs a Pillow build with AVIF decoding. In this environment run: '
                           'python -m pip install "Pillow>=11.3"')
    with Image.open(path) as original:
        oriented = ImageOps.exif_transpose(original)
        try:
            return oriented.convert("RGB")
        finally:
            if oriented is not original:
                oriented.close()


def app_directory():
    """The folder holding app.py and engine.py, or the built executable."""
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_directory():
    """Read-only files bundled by PyInstaller (sys._MEIPASS), otherwise the app folder."""
    return Path(getattr(sys, '_MEIPASS', app_directory())).resolve()


def local_data_root():
    """Per-user local application-data base folder (not roaming and not cloud-synced)."""
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support'
    return Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share')


def _writable_directory(path):
    try:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix='.write-check-', dir=str(path)):
            pass
        return True
    except OSError:
        return False


def folder_display_name(name):
    """A readable, Windows-safe album folder name that keeps capitals and spaces."""
    if not isinstance(name, str):
        raise ValueError('Enter an album name.')
    text = ' '.join(name.split())
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', text).strip(' .')
    if not text or not any(c.isalnum() for c in text):
        raise ValueError('Enter an album name containing letters or numbers.')
    if len(text) > 80:
        raise ValueError('Album names must be at most 80 characters long.')
    reserved = {'con', 'prn', 'aux', 'nul', 'others', 'family'}
    reserved.update(f'{prefix}{i}' for prefix in ('com', 'lpt') for i in range(1, 10))
    if text.split('.')[0].strip().casefold() in reserved or re.fullmatch(r'cluster_\d+', text, re.IGNORECASE):
        raise ValueError(f'"{text}" is reserved by the app. Choose another album name.')
    return text


DEFAULT_CATEGORIES = {
    "office_people": "people working in an office or office group photo",
    "family_meal": "family enjoying a meal together outdoors or in a backyard",
    "cooking_kitchen": "mother or person cooking food in a kitchen",
    "father_playing_with_kids": "father playing games or sports with kids",
    "factory_workers": "industrial workers working inside a factory",
    "empty_rooms": "an empty home interior or empty office conference room with no people",
    "ganesh_utsav": "Ganesh Utsav festival celebration with Lord Ganesha idol",
}


# Concrete concepts; synonyms are prompts, not competing labels.
SEMANTIC_CONCEPTS = (
    ('Aircraft', 'commercial passenger airplanes and fixed-wing aircraft flying, landing or parked'),
    ('Helicopters', 'rotorcraft and helicopters on the ground or in flight'),
    ('Drones', 'small unmanned aircraft and quadcopters'),
    ('Airports', 'airport terminals runways and aircraft gates'),
    ('Ships', 'large passenger ships, cargo ships and vessels at sea or port'),
    ('Boats', 'small motorboats sailboats and fishing boats'),
    ('Submarines', 'submersible vessels and submarines'),
    ('Cars', 'passenger automobiles and sedans on roads or parked'),
    ('Trucks', 'large freight trucks and lorries'),
    ('Buses', 'public transit buses and coaches'),
    ('Motorcycles', 'motorbikes and scooters'),
    ('Bicycles', 'bicycles and cyclists'),
    ('Trains', 'railway trains and locomotives'),
    ('Railway stations', 'train platforms and rail stations'),
    ('Roads', 'roads and highways with lanes and traffic'),
    ('Bridges', 'bridges spanning rivers or roads'),
    ('Traffic signs', 'road signs and traffic lights'),
    ('Construction vehicles', 'excavators bulldozers and cranes'),
    ('Farm tractors', 'agricultural tractors and farm vehicles'),
    ('Fire engines', 'fire trucks and firefighting vehicles'),
    ('Ambulances', 'medical emergency vehicles'),
    ('Harbors', 'docks marinas and harbors'),
    ('Office work', 'people working at desks or in offices'),
    ('Business meetings', 'people in meetings around a conference table'),
    ('Team photographs', 'group portraits of colleagues or teams'),
    ('Portraits', 'a close-up portrait of a person'),
    ('Children', 'young children playing or posing'),
    ('Babies', 'infants and newborn babies'),
    ('Family gatherings', 'families spending time together'),
    ('Couples', 'two people posing or spending time together'),
    ('Crowds', 'large gatherings of people'),
    ('Students', 'students studying or attending classes'),
    ('Teachers', 'teachers teaching a class'),
    ('Medical staff', 'doctors nurses and medical professionals'),
    ('Factory workers', 'industrial workers operating equipment'),
    ('Construction workers', 'workers at a construction site'),
    ('Farmers', 'people working on farms'),
    ('Athletes', 'people practicing sports or exercising'),
    ('Musicians', 'people performing music'),
    ('Dancers', 'people dancing'),
    ('Chefs', 'cooks preparing food'),
    ('Police officers', 'police and law enforcement personnel'),
    ('Firefighters', 'firefighters working in protective clothing'),
    ('Sailors', 'crew members aboard ships'),
    ('Weddings', 'wedding ceremonies brides and grooms'),
    ('Birthday parties', 'birthday cakes decorations and celebrations'),
    ('Concerts', 'live music concerts and stages'),
    ('Festivals', 'cultural festivals and festive celebrations'),
    ('Religious ceremonies', 'religious gatherings and worship'),
    ('Ganesh idols', 'Lord Ganesha statues and Ganesh festival decorations'),
    ('Graduations', 'graduation ceremonies and gowns'),
    ('Conferences', 'professional events lectures and speakers'),
    ('Exhibitions', 'trade shows and exhibition booths'),
    ('Parades', 'people marching in a parade'),
    ('Sporting events', 'sports matches and tournaments'),
    ('Family meals', 'people eating a meal together at a table'),
    ('Cooking', 'food being prepared in a kitchen'),
    ('Food dishes', 'prepared meals and plated food'),
    ('Pizza', 'pizza with toppings'),
    ('Bread and bakery', 'bread pastries and baked goods'),
    ('Fruit', 'fresh fruits'),
    ('Vegetables', 'fresh vegetables and produce'),
    ('Desserts', 'cakes sweets and desserts'),
    ('Coffee and tea', 'cups of coffee tea and hot drinks'),
    ('Restaurants', 'restaurant dining spaces and tables'),
    ('Grocery stores', 'supermarkets and grocery shelves'),
    ('Residential houses', 'houses and residential buildings'),
    ('Apartment buildings', 'apartment blocks and flats'),
    ('Office buildings', 'commercial office buildings'),
    ('Skyscrapers', 'very tall city buildings'),
    ('Factories', 'factory buildings and industrial facilities'),
    ('Warehouses', 'warehouse interiors and storage shelves'),
    ('Construction sites', 'buildings under construction'),
    ('Temples', 'temple buildings and shrines'),
    ('Churches', 'church buildings and cathedrals'),
    ('Mosques', 'mosque buildings and minarets'),
    ('Castles', 'castles and historic forts'),
    ('Monuments', 'historic monuments and statues'),
    ('City streets', 'urban street scenes'),
    ('City skylines', 'city skylines and clusters of buildings'),
    ('Villages', 'rural village buildings and streets'),
    ('Living rooms', 'home living rooms and sofas'),
    ('Bedrooms', 'bedrooms with beds'),
    ('Kitchens', 'kitchen interiors and appliances'),
    ('Bathrooms', 'bathrooms and fixtures'),
    ('Empty rooms', 'unoccupied empty interior rooms'),
    ('Conference rooms', 'meeting rooms and conference tables'),
    ('Classrooms', 'school classrooms and desks'),
    ('Libraries', 'libraries and bookshelves'),
    ('Hospitals', 'hospital interiors and medical facilities'),
    ('Hotels', 'hotel rooms and hotel lobbies'),
    ('Shops', 'retail stores and shop interiors'),
    ('Furniture', 'chairs tables and furniture'),
    ('Gardens', 'landscaped gardens and plants'),
    ('Parks', 'public parks and lawns'),
    ('Mountains', 'mountain ranges and peaks'),
    ('Forests', 'woods and forest landscapes'),
    ('Rivers', 'rivers and streams'),
    ('Lakes', 'lakes and ponds'),
    ('Beaches', 'sandy beaches and coastline'),
    ('Waterfalls', 'waterfalls and cascades'),
    ('Deserts', 'desert sand dunes and arid landscapes'),
    ('Snow landscapes', 'snowy winter landscapes'),
    ('Caves', 'caves and rock caverns'),
    ('Cliffs', 'rocky cliffs and escarpments'),
    ('Fields', 'agricultural fields and crops'),
    ('Flowers', 'flowers and blossoms'),
    ('Trees', 'individual trees and branches'),
    ('Sunsets', 'sunsets and sunrise landscapes'),
    ('Ocean waves', 'waves and open ocean scenery'),
    ('Islands', 'islands surrounded by water'),
    ('Dogs', 'domestic dogs and puppies'),
    ('Cats', 'domestic cats and kittens'),
    ('Birds', 'birds perched or flying'),
    ('Horses', 'horses and ponies'),
    ('Cattle', 'cows and cattle'),
    ('Sheep and goats', 'sheep and goats on farms'),
    ('Elephants', 'elephants in natural settings'),
    ('Big cats', 'lions tigers and leopards'),
    ('Deer', 'deer and antelope'),
    ('Monkeys', 'monkeys and apes'),
    ('Fish', 'fish in water or aquariums'),
    ('Marine mammals', 'whales dolphins and seals'),
    ('Insects', 'insects butterflies and beetles'),
    ('Reptiles', 'snakes lizards and turtles'),
    ('Robots', 'industrial and humanoid robots'),
    ('Industrial machinery', 'factory machines and industrial equipment'),
    ('Engines', 'motors and mechanical engines'),
    ('Mechanical parts', 'gears bearings and machine components'),
    ('Tools', 'hand tools and workshop equipment'),
    ('Electrical panels', 'electrical cabinets wiring and switchgear'),
    ('Circuit boards', 'printed circuit boards and electronic components'),
    ('Computers', 'desktop computers and laptops'),
    ('Smartphones', 'mobile phones and smartphones'),
    ('Cameras', 'photographic cameras and lenses'),
    ('Displays', 'computer screens and monitors'),
    ('Scientific instruments', 'laboratory instruments and scientific equipment'),
    ('Medical equipment', 'medical devices and hospital machines'),
    ('Solar panels', 'photovoltaic panels and solar installations'),
    ('Wind turbines', 'wind turbines and wind farms'),
    ('Power lines', 'electric power transmission towers and cables'),
    ('Satellites', 'satellites and spacecraft'),
    ('Rockets', 'space launch rockets'),
    ('Radar equipment', 'radar antenna dishes and sensors'),
    ('Navigation displays', 'marine or aviation navigation display instruments'),
    ('Control rooms', 'control centers with consoles and screens'),
    ('Ship bridges', 'ship bridge interiors and marine navigation consoles'),
    ('Cockpits', 'aircraft flight decks and cockpit controls'),
    ('Documents', 'paper documents and printed text pages'),
    ('Receipts', 'receipts and invoices'),
    ('Books', 'books and printed publications'),
    ('Handwritten notes', 'handwritten notes on paper'),
    ('Screenshots', 'digital application or website screenshots'),
    ('Charts and graphs', 'data charts and graphs'),
    ('Maps', 'geographic maps and navigation maps'),
    ('Technical drawings', 'engineering drawings and blueprints'),
    ('Diagrams', 'schematic diagrams and flowcharts'),
    ('Logos', 'logos and brand symbols'),
    ('Posters', 'printed posters and advertisements'),
    ('Presentations', 'presentation slides with text and graphics'),
    ('Forms', 'forms and structured paperwork'),
    ('Paintings', 'paintings and fine art'),
    ('Sculptures', 'sculptures and statues'),
    ('Illustrations', 'drawings and digital illustrations'),
    ('Clothing', 'clothes and garments'),
    ('Shoes', 'footwear and shoes'),
    ('Jewelry', 'jewelry and ornaments'),
    ('Bags', 'bags backpacks and luggage'),
    ('Watches', 'wristwatches and clocks'),
    ('Swimming pools', 'swimming pools and swimming facilities'),
    ('Football', 'soccer games and football fields'),
    ('Cricket', 'cricket players and cricket grounds'),
    ('Basketball', 'basketball games and courts'),
    ('Tennis', 'tennis players and courts'),
    ('Golf', 'golf courses and golfers'),
    ('Gym workouts', 'people exercising in a gym'),
    ('Running', 'people running or jogging'),
    ('Swimming', 'people swimming in water'),
    ('Hiking', 'people hiking on trails'),
    ('Camping', 'tents and camping outdoors'),
    ('Boating', 'people boating or sailing for recreation'),
    ('Fishing', 'people fishing with rods or nets'),
)


class ScanCancelled(Exception):
    """Internal cooperative cancellation, caught by process_images."""


def _cancelled(event):
    if event is not None and event.is_set():
        raise ScanCancelled()


def _inside(path, directory):
    """Path-component comparison; handles drive differences and symlinks."""
    try:
        p = os.path.normcase(str(Path(path).resolve()))
        root = os.path.normcase(str(Path(directory).resolve()))
        return os.path.commonpath([p, root]) == root
    except (OSError, ValueError, RuntimeError):
        return False


def sanitize_name(name: str) -> str:
    """Make one Windows-safe folder name; never accept a path."""
    if not isinstance(name, str) or any(c in name for c in '/\\:') or '..' in name:
        raise ValueError("Use a category name, not a folder path.")
    cleaned = re.sub(r"[^a-zA-Z0-9\s_-]", "", name.strip().lower())
    cleaned = re.sub(r"[\s-]+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Enter a category name containing letters or numbers.")
    if len(cleaned) > 80:
        raise ValueError("Category names must be at most 80 characters long.")
    reserved = {"con", "prn", "aux", "nul", "others"}
    reserved.update(f"{prefix}{i}" for prefix in ("com", "lpt") for i in range(1, 10))
    if cleaned in reserved:
        raise ValueError(f"'{cleaned}' is reserved. Choose another category name.")
    return cleaned


def _atomic_json(path, data):
    """Replace a settings/report file only after a complete successful write."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".sorter-", suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        _retry_io(lambda: os.replace(temporary, path))
    finally:
        if temporary is not None:
            _remove_own_temporary(temporary)


def _retry_io(operation, event=None):
    """Retry short-lived Windows sharing/permission failures, with cancellation.

    Permanent permission failures are still reported. This never changes permissions
    on an input photograph and never treats a failed operation as successful.
    """
    delays = (0.08, 0.16, 0.32, 0.64, 1.0)
    for attempt in range(len(delays) + 1):
        _cancelled(event)
        try:
            return operation()
        except OSError as exc:
            transient = isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32, 33)
            if not transient or attempt == len(delays):
                raise
            if event is not None:
                if event.wait(delays[attempt]):
                    raise ScanCancelled()
            else:
                time.sleep(delays[attempt])


def _remove_own_temporary(path):
    """Best-effort cleanup of a newly created temporary/placeholder, never a source."""
    path = Path(path)
    try:
        if not path.exists() or path.is_symlink():
            return
        # copystat can copy the Windows read-only flag onto our staging file.
        path.chmod(path.stat().st_mode | stat.S_IWRITE)
        _retry_io(lambda: path.unlink(missing_ok=True))
    except OSError:
        # Preserve the original error. Hidden staging files are never gallery items.
        pass


# BEGIN V1_4 LIBRARY FEATURES
class EngineFeatures:
    """Local library tools layered onto the V1.3 sorter and its existing models."""

    def _initialize_v14_database(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS media_info (
                file_hash TEXT PRIMARY KEY, width INTEGER NOT NULL, height INTEGER NOT NULL,
                size INTEGER NOT NULL, taken_at TEXT NOT NULL, added_at REAL NOT NULL,
                date_source TEXT NOT NULL, format TEXT NOT NULL DEFAULT '');
            CREATE TABLE IF NOT EXISTS library_flags (
                output_root TEXT NOT NULL, file_hash TEXT NOT NULL, favorite INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(output_root,file_hash));
            CREATE TABLE IF NOT EXISTS category_examples (
                model_key TEXT NOT NULL, file_hash TEXT NOT NULL, category TEXT NOT NULL,
                label INTEGER NOT NULL, created REAL NOT NULL,
                PRIMARY KEY(model_key,file_hash,category));
            CREATE TABLE IF NOT EXISTS photo_people_overrides (
                output_root TEXT NOT NULL, file_hash TEXT NOT NULL, members TEXT NOT NULL,
                updated REAL NOT NULL, PRIMARY KEY(output_root,file_hash));
            CREATE TABLE IF NOT EXISTS action_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT, output_root TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, label TEXT NOT NULL,
                created REAL NOT NULL, undone INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS near_fingerprints (
                file_hash TEXT PRIMARY KEY, version TEXT NOT NULL, phash TEXT NOT NULL,
                dhash TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                pixels BLOB NOT NULL, usable INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS near_groups (
                output_root TEXT NOT NULL, group_id TEXT NOT NULL, members TEXT NOT NULL,
                recommended_id TEXT NOT NULL, decision TEXT, created REAL NOT NULL,
                PRIMARY KEY(output_root,group_id));
            CREATE TABLE IF NOT EXISTS near_quarantine (
                output_root TEXT NOT NULL, file_hash TEXT NOT NULL, old_relative TEXT NOT NULL,
                recovery_relative TEXT NOT NULL, group_id TEXT NOT NULL, action_id INTEGER NOT NULL,
                PRIMARY KEY(output_root,recovery_relative));
        ''')

    @staticmethod
    def _visible_relative(relative):
        parts = Path(relative).parts
        return bool(parts) and not any(part.startswith('.') for part in parts)

    def _record_media_info(self, db, output, digest, path, source_path=None):
        """Read EXIF once per content hash. Never write metadata into an image."""
        if db.execute('SELECT 1 FROM media_info WHERE file_hash=?', (digest,)).fetchone():
            return
        import datetime
        p = Path(path)
        stat = p.stat()
        taken = datetime.datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec='seconds')
        origin = 'file_modified'
        with Image.open(p) as image:
            width, height = image.size
            fmt = image.format or p.suffix.lstrip('.').upper()
            try:
                exif = image.getexif()
                nested = exif.get_ifd(34665) if hasattr(exif, 'get_ifd') else {}
                raw = nested.get(36867) or exif.get(36867) or nested.get(36868) or exif.get(306)
                if isinstance(raw, bytes):
                    raw = raw.decode('ascii', 'ignore')
                if raw:
                    parsed = datetime.datetime.strptime(str(raw).strip().strip('\x00'), '%Y:%m:%d %H:%M:%S')
                    taken = parsed.isoformat(timespec='seconds')
                    origin = 'exif'
            except (ValueError, TypeError, KeyError, OSError):
                pass
        db.execute('INSERT OR IGNORE INTO media_info VALUES(?,?,?,?,?,?,?,?)',
                   (digest, int(width), int(height), int(stat.st_size), taken, time.time(), origin, fmt))

    def _visible_records(self, db, output):
        key = self._output_key(output)
        records = []
        for relative, digest in db.execute('SELECT relative_path,file_hash FROM output_files WHERE output_root=?',
                                           (key,)).fetchall():
            if not self._visible_relative(relative):
                continue
            path = self._safe_tracked_path(output, relative)
            if path is not None:
                records.append(dict(path=str(path), relative=relative, file_hash=digest))
        return records

    def library_metadata(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        result = {}
        with self._connect() as db:
            records = self._visible_records(db, output)
            for row in records:
                try:
                    self._record_media_info(db, output, row['file_hash'], row['path'])
                except (OSError, ValueError, RuntimeError) as exc:
                    self.logger.warning('Could not read media metadata for %s: %s', row['path'], exc)
            data = {r[0]: r[1:] for r in db.execute('SELECT file_hash,width,height,size,taken_at,added_at,date_source,format '
                                                    'FROM media_info')}
            flags = dict(db.execute('SELECT file_hash,favorite FROM library_flags WHERE output_root=?',
                                    (self._output_key(output),)))
            for row in records:
                values = data.get(row['file_hash'])
                if values is not None:
                    width, height, size, taken, added, origin, fmt = values
                    result[row['path']] = dict(file_hash=row['file_hash'], width=width, height=height, size=size,
                        taken_at=taken, added_at=added, date_source=origin, format=fmt,
                        favorite=bool(flags.get(row['file_hash'], 0)))
        return result

    def _selected_records(self, db, output, paths):
        selected = list(dict.fromkeys(str(Path(p).expanduser().absolute()) for p in paths))
        if not selected or len(selected) > MAX_SCAN_IMAGES:
            raise ValueError(f'Select between 1 and {MAX_SCAN_IMAGES:,} output photographs.')
        records = []
        for value in selected:
            p = Path(value)
            try:
                relative = p.relative_to(output).as_posix()
            except ValueError as exc:
                raise ValueError('Only photographs inside the selected output library can be changed.') from exc
            path = self._safe_tracked_path(output, relative)
            if path is None or not self._visible_relative(relative) or path.suffix.lower() not in VALID_EXTENSIONS:
                raise ValueError('The selected output photograph is missing or unavailable.')
            digest = self.get_file_hash(path)
            self._record_output(db, output, digest, path, canonical=False)
            self._record_media_info(db, output, digest, path)
            records.append(dict(path=str(path), relative=relative, file_hash=digest))
        return records

    def _record_action(self, db, output, kind, payload):
        labels = {'favorite': 'Change favorites', 'people': 'Correct people tags',
                  'near_duplicate': 'Review similar photos', 'move': 'Move photos'}
        label = str(payload.get('label') or labels.get(kind, kind.replace('_', ' ').capitalize()))
        cursor = db.execute('INSERT INTO action_journal(output_root,kind,payload,label,created) VALUES(?,?,?,?,?)',
                           (self._output_key(output), kind, json.dumps(payload, allow_nan=False), label, time.time()))
        return int(cursor.lastrowid)

    def get_undo_status(self, output_folder):
        with self._connect() as db:
            row = db.execute('SELECT id,label FROM action_journal WHERE output_root=? AND undone=0 ORDER BY id DESC LIMIT 1',
                             (self._output_key(output_folder),)).fetchone()
        return dict(available=row is not None, label=row[1] if row else '', id=row[0] if row else None)

    def set_favorite(self, output_folder, paths, value):
        output = self.validate_paths([], output_folder)
        desired = bool(value)
        with self._exclusive(), self._connect() as db:
            records = self._selected_records(db, output, paths)
            previous = {}
            for digest in dict.fromkeys(row['file_hash'] for row in records):
                row = db.execute('SELECT favorite FROM library_flags WHERE output_root=? AND file_hash=?',
                                 (self._output_key(output), digest)).fetchone()
                old = bool(row[0]) if row else False
                if old != desired:
                    previous[digest] = old
                    db.execute('INSERT INTO library_flags VALUES(?,?,?) ON CONFLICT(output_root,file_hash) '
                               'DO UPDATE SET favorite=excluded.favorite', (self._output_key(output), digest, int(desired)))
            if previous:
                self._record_action(db, output, 'favorite', dict(previous=previous,
                    label=('Favorite' if desired else 'Unfavorite') + f' {len(previous)} photo(s)'))
        return dict(updated=len(previous))

    def set_favorites(self, output_folder, paths, value):
        return self.set_favorite(output_folder, paths, value)

    def _manual_people(self, db, output, digest):
        row = db.execute('SELECT members FROM photo_people_overrides WHERE output_root=? AND file_hash=?',
                         (self._output_key(output), digest)).fetchone()
        if row is None:
            return None
        try:
            members = json.loads(row[0])
            allowed = {r[0] for r in db.execute('SELECT id FROM family_members')}
            if not isinstance(members, list) or not all(isinstance(x, str) for x in members):
                raise ValueError('Invalid manual people tags')
            return list(dict.fromkeys(x for x in members if x in allowed))
        except (ValueError, TypeError):
            self._warn('An invalid manual people override was ignored; correct the photo tags again.')
            return None

    def set_photo_people(self, output_folder, paths, member_ids):
        output = self.validate_paths([], output_folder)
        members = list(dict.fromkeys(str(x) for x in member_ids))
        with self._exclusive(), self._connect() as db:
            allowed = {r[0] for r in db.execute('SELECT id FROM family_members')}
            if not set(members).issubset(allowed):
                raise ValueError('A selected person no longer exists. Refresh the people list.')
            records = self._selected_records(db, output, paths)
            previous, matches = {}, {}
            for digest in dict.fromkeys(row['file_hash'] for row in records):
                old = self._manual_people(db, output, digest)
                if old is not None and set(old) == set(members):
                    continue
                previous[digest] = old
                matches[digest] = [dict(member_id=r[0], score=r[1]) for r in db.execute(
                    'SELECT member_id,score FROM family_matches WHERE output_root=? AND file_hash=?',
                    (self._output_key(output), digest))]
                db.execute('INSERT OR REPLACE INTO photo_people_overrides VALUES(?,?,?,?)',
                           (self._output_key(output), digest, json.dumps(members), time.time()))
                db.execute('DELETE FROM family_matches WHERE output_root=? AND file_hash=?',
                           (self._output_key(output), digest))
                for member_id in members:
                    db.execute('INSERT INTO family_matches VALUES(?,?,?,?)',
                               (self._output_key(output), digest, member_id, 1.0))
            if previous:
                self._record_action(db, output, 'people', dict(previous=previous, matches=matches,
                                    label=f'Correct people in {len(previous)} photo(s)'))
        return dict(updated=len(previous))

    def _learning_snapshot(self, db, digests):
        result = []
        for digest in dict.fromkeys(digests):
            for row in db.execute('SELECT model_key,file_hash,category,label,created FROM category_examples '
                                  'WHERE model_key=? AND file_hash=?', (self.model_key, digest)):
                result.append(dict(zip(('model_key', 'file_hash', 'category', 'label', 'created'), row)))
        return result

    def _restore_learning_snapshot(self, db, snapshot, digests):
        wanted = set(digests)
        for digest in wanted:
            db.execute('DELETE FROM category_examples WHERE model_key=? AND file_hash=?', (self.model_key, digest))
        for row in snapshot:
            if row['file_hash'] not in wanted or row['model_key'] != self.model_key:
                continue
            db.execute('INSERT OR REPLACE INTO category_examples VALUES(?,?,?,?,?)',
                       tuple(row[k] for k in ('model_key', 'file_hash', 'category', 'label', 'created')))
        self._learned_vectors_cache = None

    def _learn_category(self, db, digest, target, previous_category=None):
        """Supervision comes exclusively from an explicit manual assignment."""
        if target not in self.categories:
            return False
        now = time.time()
        db.execute('UPDATE category_examples SET label=-1,created=? WHERE model_key=? AND file_hash=? '
                   'AND category<>? AND label=1', (now, self.model_key, digest, target))
        db.execute('INSERT OR REPLACE INTO category_examples VALUES(?,?,?,?,?)',
                   (self.model_key, digest, target, 1, now))
        if previous_category in self.categories and previous_category != target:
            db.execute('INSERT OR REPLACE INTO category_examples VALUES(?,?,?,?,?)',
                       (self.model_key, digest, previous_category, -1, now))
        self._learned_vectors_cache = None
        return True

    def _category_scores(self, embedding, names, text_matrix):
        raw = np.asarray(text_matrix @ embedding, dtype=np.float32)
        if not names:
            return raw
        cache = getattr(self, '_learned_vectors_cache', None)
        if cache is None or cache[0] != self.model_key:
            learned = {}
            with self._connect() as db:
                rows = db.execute('SELECT e.category,e.label,v.dimension,v.vector FROM category_examples e '
                                  'JOIN embeddings v ON e.model_key=v.model_key AND e.file_hash=v.file_hash '
                                  'WHERE e.model_key=? ORDER BY e.created DESC,e.rowid DESC', (self.model_key,)).fetchall()
            counts = {}
            for category, label, dimension, blob in rows:
                if counts.get(category, 0) >= 100:
                    continue
                try:
                    vector = np.frombuffer(blob, dtype='<f4').copy()
                    norm = float(np.linalg.norm(vector))
                    if vector.size != dimension or vector.size != len(embedding) or not np.isfinite(vector).all() or norm < 1e-8:
                        continue
                    learned.setdefault((category, int(label)), []).append(vector / norm)
                    counts[category] = counts.get(category, 0) + 1
                except (TypeError, ValueError):
                    continue
            cache = self.model_key, {key: np.asarray(value) for key, value in learned.items()}
            self._learned_vectors_cache = cache
        result = raw.copy()
        for index, name in enumerate(names):
            adjustment = 0.0
            for sign in (1, -1):
                vectors = cache[1].get((name, sign))
                if vectors is None:
                    continue
                similarities = np.sort(vectors @ embedding)[-3:]
                # Image/image and image/text scores are not interchangeable.
                # Only close approved examples produce a small bounded adjustment.
                support = np.clip((similarities - .65) / .25, 0, 1).sum() / 3.0
                adjustment += sign * .06 * min(float(support), 1.0)
            result[index] += np.clip(adjustment, -.06, .06)
        return result

    def learning_summary(self):
        with self._connect() as db:
            rows = db.execute('SELECT category,label,COUNT(*) FROM category_examples WHERE model_key=? '
                              'GROUP BY category,label', (self.model_key,)).fetchall()
        result = {}
        for category, label, count in rows:
            result.setdefault(category, dict(positive=0, negative=0))['positive' if label == 1 else 'negative'] = count
        return result

    def _encode_search_query(self, query):
        self.load_model(self.device_preference)
        try:
            with self._inference_context(), self._amp_context():
                tokens = self.tokenizer([query]).to(self.device)
                vector = self.model.encode_text(tokens).float()
                vector = vector / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                array = vector[0].cpu().numpy().astype(np.float32)
        except RuntimeError as exc:
            if self.device != 'cuda' or not self._is_oom(exc):
                raise
            exc.__traceback__ = None
            self._use_cpu('GPU memory was full during search; using CPU.')
            saved = self.device_preference
            self.device_preference = 'cpu'
            try:
                return self._encode_search_query(query)
            finally:
                self.device_preference = saved
        if not np.isfinite(array).all() or np.linalg.norm(array) < 1e-8:
            raise RuntimeError('The search model returned an invalid embedding.')
        return array / np.linalg.norm(array)

    def search_images(self, output_folder, query, person_ids=None, match_all=True, favorites=False,
                      cancel_event=None, progress_callback=None, min_score=None):
        query = str(query or '').strip()
        if len(query) > 500:
            raise ValueError('Use a search description of at most 500 characters.')
        if min_score is not None and (not np.isfinite(float(min_score)) or not -1 <= float(min_score) <= 1):
            raise ValueError('Minimum similarity must be between -1 and 1, or left unset.')
        output = self.validate_paths([], output_folder)
        wanted = set(str(x) for x in (person_ids or []))
        with self._exclusive(), self._connect() as db:
            self.last_search_errors = []
            records = self._visible_records(db, output)
            if len(records) > MAX_SCAN_IMAGES:
                raise ValueError(f'Search supports up to {MAX_SCAN_IMAGES:,} output photographs.')
            allowed = {r[0] for r in db.execute('SELECT id FROM family_members')}
            if not wanted.issubset(allowed):
                raise ValueError('A selected person no longer exists. Refresh the filters.')
            labels = self.family_labels(output) if wanted else {}
            flags = dict(db.execute('SELECT file_hash,favorite FROM library_flags WHERE output_root=?',
                                    (self._output_key(output),)))
            records = [row for row in records if (not favorites or flags.get(row['file_hash'], 0))
                       and (not wanted or (wanted.issubset(set(labels.get(row['path'], []))) if match_all
                                           else bool(wanted.intersection(labels.get(row['path'], [])))))]
            _cancelled(cancel_event)
            if not query or not records:
                return [dict(path=row['path'], score=0.0) for row in sorted(records, key=lambda r: r['path'].casefold())]
            needle = self._encode_search_query(query)
            result = []
            for index, row in enumerate(records):
                _cancelled(cancel_event)
                try:
                    # The output may have been edited externally since it was indexed.
                    digest = self.get_file_hash(row['path'], cancel_event)
                    if digest != row['file_hash']:
                        self.last_search_errors.append(dict(path=row['path'], error='Output changed; rescan or refresh its index first.'))
                        continue
                    vector = self._cached_embedding(db, digest)
                    if vector is None:
                        vector = self.get_image_embedding(row['path'])
                        if self.get_file_hash(row['path'], cancel_event) != digest:
                            raise OSError('Image changed during search indexing.')
                        self._save_embedding(db, digest, vector)
                    score = float(vector @ needle)
                    if min_score is None or score >= float(min_score):
                        result.append(dict(path=row['path'], score=score))
                except ScanCancelled:
                    raise
                except (OSError, ValueError, RuntimeError) as exc:
                    self.last_search_errors.append(dict(path=row['path'], error=str(exc)))
                if progress_callback:
                    progress_callback(index + 1, len(records), 'Searching indexed photographs')
            return sorted(result, key=lambda row: (-row['score'], row['path'].casefold()))

    # ----------------------- Potential similar copies -----------------------

    def _near_fingerprint(self, db, path, digest, event=None):
        """Content-keyed perceptual fingerprints; no model and no photo edits."""
        version = 'phash-dhash-rgb64-v1'
        row = db.execute('SELECT phash,dhash,width,height,pixels,usable FROM near_fingerprints '
                         'WHERE file_hash=? AND version=?', (digest, version)).fetchone()
        if row is not None:
            try:
                pixels = np.frombuffer(row[4], dtype=np.uint8).reshape(64, 64, 3)
                return dict(hash=digest, phash=int(row[0], 16), dhash=int(row[1], 16),
                            width=int(row[2]), height=int(row[3]), pixels=pixels, usable=bool(row[5]))
            except (ValueError, TypeError):
                pass
        _cancelled(event)
        before = self._fingerprint(path)
        with open_rgb(path) as image:
            width, height = image.size
            pixels = np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8).copy()
            gray = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
            dh = np.asarray(image.convert('L').resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float32)
        if self._fingerprint(path) != before or self.get_file_hash(path, event) != digest:
            raise OSError('The output photograph changed while checking similarity; refresh and retry.')
        basis = getattr(self, '_near_dct_basis', None)
        if basis is None:
            x = np.arange(32, dtype=np.float32) + .5
            basis = np.cos(np.arange(8, dtype=np.float32)[:, None] * x[None, :] * (np.pi / 32))
            self._near_dct_basis = basis
        coefficients = (basis @ gray @ basis.T).ravel()
        median = float(np.median(coefficients[1:]))
        pbits = coefficients > median
        pbits[0] = False  # Ignore brightness/DC.
        dbits = (dh[:, 1:] > dh[:, :-1]).ravel()
        phash = sum(int(bit) << index for index, bit in enumerate(pbits))
        dhash = sum(int(bit) << index for index, bit in enumerate(dbits))
        contrast = float(gray.std()) / 255.0
        texture = (float(np.abs(np.diff(gray, axis=0)).mean()) +
                   float(np.abs(np.diff(gray, axis=1)).mean())) / 510.0
        usable = min(width, height) >= 32 and contrast >= .055 and texture >= .007
        db.execute('INSERT OR REPLACE INTO near_fingerprints VALUES(?,?,?,?,?,?,?,?)',
                   (digest, version, format(phash, '016x'), format(dhash, '016x'),
                    width, height, pixels.tobytes(), int(usable)))
        return dict(hash=digest, phash=phash, dhash=dhash, width=width, height=height,
                    pixels=pixels, usable=usable)

    @staticmethod
    def _near_pixel_match(left, right):
        """Conservative verification of resized pixels, not semantic similarity."""
        if not left['usable'] or not right['usable'] or left['hash'] == right['hash']:
            return False
        aspect_left = left['width'] / left['height']
        aspect_right = right['width'] / right['height']
        if abs(aspect_left / aspect_right - 1.0) > .01:
            return False
        if (left['phash'] ^ right['phash']).bit_count() > 4:
            return False
        if (left['dhash'] ^ right['dhash']).bit_count() > 5:
            return False
        delta = np.abs(left['pixels'].astype(np.float32) - right['pixels'].astype(np.float32)) / 255.0
        if float(np.sqrt(np.mean(delta * delta))) > .028:
            return False
        # Local checks reject many burst frames that share a scene but differ in
        # a small subject. Similarity remains a suggestion requiring a decision.
        if float(np.quantile(delta, .95)) > .060 or float(np.quantile(delta, .995)) > .15:
            return False
        blocks = delta.reshape(8, 8, 8, 8, 3).transpose(0, 2, 1, 3, 4)
        if float(np.sqrt(np.mean(blocks * blocks, axis=(2, 3, 4))).max()) > .065:
            return False
        return True

    def find_near_duplicates(self, output_folder, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        key = self._output_key(output)
        report = dict(checked=0, groups=0, pending=0, errors=[], cancelled=False)
        with self._exclusive(), self._connect() as db:
            records = self._visible_records(db, output)
            if len(records) > MAX_SCAN_IMAGES:
                raise ValueError(f'Similar-photo checking supports up to {MAX_SCAN_IMAGES:,} output photographs.')
            unique = {}
            for record in records:
                unique.setdefault(record['file_hash'], []).append(record)
            fingerprints, groups = [], []
            try:
                for index, (digest, copies) in enumerate(sorted(unique.items())):
                    _cancelled(cancel_event)
                    record = copies[0]
                    try:
                        for candidate in copies:
                            try:
                                if self._scan_hash(db, candidate['path'], cancel_event)[0] == digest:
                                    record = candidate
                                    break
                            except OSError:
                                continue
                        else:
                            raise OSError('This output photo changed; refresh its index before checking similarity.')
                        fingerprint = self._near_fingerprint(db, record['path'], digest, cancel_event)
                        fingerprint['size'] = Path(record['path']).stat().st_size
                        if fingerprint['usable']:
                            fingerprints.append(fingerprint)
                        report['checked'] += 1
                    except ScanCancelled:
                        raise
                    except (OSError, ValueError, RuntimeError) as exc:
                        report['errors'].append(dict(path=record['path'], error=str(exc)))
                    if progress_callback:
                        progress_callback(index + 1, len(unique), 'Checking visual fingerprints')
                db.commit()  # Completed fingerprints remain useful after cancellation.
                comparisons, limited = 0, False
                # Each group has a fixed anchor. We never join groups through a
                # chain of successively different pictures.
                for index, item in enumerate(fingerprints):
                    _cancelled(cancel_event)
                    matched = False
                    for candidate in groups:
                        anchor = candidate[0]
                        if (item['phash'] ^ anchor['phash']).bit_count() > 4:
                            continue
                        if (item['dhash'] ^ anchor['dhash']).bit_count() > 5:
                            continue
                        comparisons += 1
                        if comparisons % 32 == 0:
                            _cancelled(cancel_event)
                        if comparisons > 100_000:
                            limited = True
                            break
                        if self._near_pixel_match(item, anchor):
                            candidate.append(item)
                            matched = True
                            break
                    if limited:
                        report['errors'].append(dict(path=str(output), error=
                            'The comparison budget was reached. Results are partial; some potential copies were not compared.'))
                        break
                    if not matched:
                        groups.append([item])
                    if progress_callback and (index % 32 == 0 or index + 1 == len(fingerprints)):
                        progress_callback(index + 1, len(fingerprints), 'Verifying potential similar copies')
                for group in groups:
                    if len(group) < 2:
                        continue
                    hashes = sorted(item['hash'] for item in group)
                    group_id = hashlib.sha256(('near-v1\0' + '\0'.join(hashes)).encode()).hexdigest()
                    recommended = max(group, key=lambda item: (item['width'] * item['height'],
                        item['size'], item['hash']))['hash']
                    db.execute('INSERT INTO near_groups VALUES(?,?,?,?,NULL,?) '
                               'ON CONFLICT(output_root,group_id) DO UPDATE SET members=excluded.members, '
                               'recommended_id=excluded.recommended_id',
                               (key, group_id, json.dumps(hashes), recommended, time.time()))
                    report['groups'] += 1
            except ScanCancelled:
                report['cancelled'] = True
            # Never discard older pending/decided groups: Keep both persists
            # across rescans, and Undo can restore previously hidden candidates.
            db.commit()
        report['pending'] = len(self.get_near_duplicate_groups(output))
        return report

    def _near_representatives(self, db, output, wanted, event=None):
        """Choose a verified representative, including fallback exact copies."""
        result = {}
        if not wanted:
            return result
        for item in self._visible_records(db, output):
            digest = item['file_hash']
            if digest not in wanted or digest in result:
                continue
            _cancelled(event)
            try:
                if self.get_file_hash(item['path'], event) == digest:
                    result[digest] = item
            except OSError:
                continue
        return result

    def get_near_duplicate_groups(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        result = []
        with self._connect() as db:
            rows = db.execute('SELECT group_id,members,recommended_id,decision FROM near_groups '
                              'WHERE output_root=? ORDER BY created,group_id',
                              (self._output_key(output),)).fetchall()
            parsed, decided, wanted = [], [], set()
            for group_id, raw, recommended, decision in rows:
                try:
                    hashes = json.loads(raw)
                    if not isinstance(hashes, list) or not all(isinstance(h, str) for h in hashes):
                        continue
                    if decision is None:
                        parsed.append((group_id, hashes, recommended))
                        wanted.update(hashes)
                    else:
                        decided.append(set(hashes))
                except (ValueError, TypeError):
                    continue
            available = self._near_representatives(db, output, wanted)
            metadata = {r[0]: r[1:] for r in db.execute('SELECT file_hash,width,height,size FROM media_info')}
            for group_id, hashes, recommended in parsed:
                try:
                    if any(set(hashes).issubset(previous) for previous in decided):
                        continue
                    members = []
                    for digest in hashes:
                        record = available.get(digest)
                        if record is None:
                            continue
                        width, height, size = metadata.get(digest, (0, 0, 0))
                        members.append(dict(id=digest, path=record['path'], name=Path(record['path']).name,
                                            file_hash=digest, width=width, height=height, size=size))
                    if len(members) < 2:
                        continue
                    if recommended not in {m['id'] for m in members}:
                        recommended = max(members, key=lambda m: (m['width'] * m['height'], m['size'], m['id']))['id']
                    result.append(dict(id=group_id, kind='similar', members=members, recommended_id=recommended))
                except (ValueError, TypeError):
                    continue
        # Growing a pending two-photo group into a three-photo group should show
        # one review card. Saved Keep-both decisions are retained in the database.
        visible = []
        for group in sorted(result, key=lambda r: (-len(r['members']), r['id'])):
            members = {m['id'] for m in group['members']}
            if not any(members.issubset({m['id'] for m in previous['members']}) for previous in visible):
                visible.append(group)
        return visible

    def _near_excluded(self, db, output, digest, event=None):
        """A hidden copy stays hidden; separately kept visible exact copies win."""
        key = self._output_key(output)
        rows = db.execute('SELECT recovery_relative FROM near_quarantine WHERE output_root=? AND file_hash=?',
                          (key, digest)).fetchall()
        if not rows:
            return False
        for relative, in db.execute('SELECT relative_path FROM output_files WHERE output_root=? AND file_hash=?',
                                    (key, digest)):
            if self._visible_relative(relative):
                path = self._safe_tracked_path(output, relative)
                try:
                    if path is not None and self.get_file_hash(path, event) == digest:
                        return False
                except OSError:
                    pass
        for relative, in rows:
            path = self._safe_tracked_path(output, relative)
            try:
                if path is not None and self.get_file_hash(path, event) == digest:
                    return True
            except OSError:
                pass
        return False

    def resolve_near_duplicate(self, output_folder, group_id, choice, keep_id=None, cancel_event=None):
        if choice not in ('one', 'both'):
            raise ValueError('Choose Keep one or Keep both.')
        if not re.fullmatch(r'[0-9a-f]{64}', str(group_id)):
            raise ValueError('Invalid similar-photo group; refresh the review list.')
        output = self.validate_paths([], output_folder)
        key = self._output_key(output)
        report = dict(kept=0, quarantined=0, errors=[], cancelled=False)
        with self._exclusive(), self._connect() as db:
            row = db.execute('SELECT members,recommended_id,decision FROM near_groups WHERE output_root=? AND group_id=?',
                             (key, group_id)).fetchone()
            if row is None:
                raise ValueError('This similar-photo group no longer exists; check again.')
            if row[2] is not None:
                return report
            hashes = json.loads(row[0])
            try:
                _cancelled(cancel_event)
                available = self._near_representatives(db, output, set(hashes), cancel_event)
            except ScanCancelled:
                report['cancelled'] = True
                return report
            members = [available[digest] for digest in hashes if digest in available]
            if len(members) < 2:
                raise ValueError('A photograph changed or is missing; refresh and check similarity again.')
            chosen = str(keep_id or row[1])
            if chosen not in {r['file_hash'] for r in members}:
                raise ValueError('Choose the photograph to keep from this current group.')
            try:
                _cancelled(cancel_event)
                for record in members:
                    if self.get_file_hash(record['path'], cancel_event) != record['file_hash']:
                        raise ValueError('A photograph changed since similarity checking; refresh and check again.')
                kept_record = available[chosen]
                kept_stamp = self._fingerprint(kept_record['path'])
                payload = dict(moves=[], group_id=group_id, previous_decision=row[2], keep_id=chosen,
                               label='Keep all similar photos' if choice == 'both' else 'Keep one similar photo')
                action_id = self._record_action(db, output, 'near_duplicate', payload)
                if choice == 'both':
                    db.execute('UPDATE near_groups SET decision=? WHERE output_root=? AND group_id=?',
                               ('both', key, group_id))
                    report['kept'] = len(members)
                    return report
                recovery = self._subdirectory(output, ['.smartsort_recovery', uuid.uuid4().hex])
                for record in members:
                    if record['file_hash'] == chosen:
                        report['kept'] += 1
                        continue
                    _cancelled(cancel_event)
                    source = Path(record['path'])
                    try:
                        if self._fingerprint(kept_record['path']) != kept_stamp:
                            raise OSError('The selected kept photo changed during review; refresh and retry.')
                    except OSError as exc:
                        report['errors'].append(dict(path=kept_record['path'], error=str(exc)))
                        break
                    filename = record['file_hash'] + source.suffix.lower()
                    planned = dict(old_rel=record['relative'], new_rel=(recovery / filename).relative_to(output).as_posix(),
                                   hash=record['file_hash'])
                    # Save the intended move first. After a crash Undo can detect
                    # which verified copy exists; no input original is involved.
                    payload['moves'].append(planned)
                    db.execute('UPDATE action_journal SET payload=? WHERE id=?', (json.dumps(payload), action_id))
                    db.execute('INSERT OR REPLACE INTO near_quarantine VALUES(?,?,?,?,?,?)',
                               (key, record['file_hash'], planned['old_rel'], planned['new_rel'], group_id, action_id))
                    db.commit()
                    try:
                        destination = self._move_managed_copy(db, output, source, recovery, record['file_hash'],
                                                              cancel_event, filename=filename)
                        actual = destination.relative_to(output).as_posix()
                        if actual != planned['new_rel']:
                            db.execute('UPDATE near_quarantine SET recovery_relative=? WHERE output_root=? AND recovery_relative=?',
                                       (actual, key, planned['new_rel']))
                            planned['new_rel'] = actual
                            db.execute('UPDATE action_journal SET payload=? WHERE id=?', (json.dumps(payload), action_id))
                        db.commit()
                        report['quarantined'] += 1
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        report['errors'].append(dict(path=str(source), error=str(exc)))
                if not report['errors']:
                    db.execute('UPDATE near_groups SET decision=? WHERE output_root=? AND group_id=?',
                               ('one', key, group_id))
            except ScanCancelled:
                report['cancelled'] = True
        return report

    # ----------------------------- Undo journal -----------------------------

    def _undo_near_action(self, db, output, payload, event=None):
        key = self._output_key(output)
        errors = []
        for move in reversed(payload.get('moves', [])):
            _cancelled(event)
            digest, old_rel, new_rel = move['hash'], move['old_rel'], move['new_rel']
            try:
                parts = Path(new_rel).parts
                if len(parts) != 3 or parts[0] != '.smartsort_recovery' or not re.fullmatch(r'[0-9a-f]{32}', parts[1]):
                    raise ValueError('Invalid recovery location; no files were removed.')
                recovery = self._safe_tracked_path(output, new_rel)
                old = self._safe_tracked_path(output, old_rel)
                if recovery is None:
                    if old is None or self.get_file_hash(old, event) != digest:
                        raise OSError('The recovery copy is missing; restore it before retrying Undo.')
                else:
                    if self.get_file_hash(recovery, event) != digest:
                        raise OSError('A recovery copy was edited. Undo will not remove or overwrite it.')
                    if old is not None:
                        if self.get_file_hash(old, event) != digest:
                            raise OSError('The original output filename is occupied; move that file aside before Undo.')
                        # An interrupted move may retain both copies. Retire only
                        # our verified recovery copy; the visible photo is kept.
                        stamp = self._fingerprint(recovery)
                        if self._fingerprint(recovery) != stamp:
                            raise OSError('The recovery copy changed during Undo.')
                        _retry_io(lambda: recovery.unlink(), event)
                        self._move_tracking(db, output, recovery, old, digest)
                    else:
                        old_parts = Path(old_rel).parts
                        if not self._visible_relative(old_rel) or Path(old_rel).is_absolute() or '..' in old_parts:
                            raise ValueError('Invalid original output location.')
                        directory = self._subdirectory(output, list(old_parts[:-1]))
                        occupied = directory / old_parts[-1]
                        if occupied.exists() or occupied.is_symlink():
                            raise OSError('The original output filename is occupied; Undo will not overwrite it.')
                        self._move_managed_copy(db, output, recovery, directory, digest, event, filename=old_parts[-1])
                db.execute('DELETE FROM near_quarantine WHERE output_root=? AND recovery_relative=?', (key, new_rel))
                db.commit()
                try:
                    (output / new_rel).parent.rmdir()
                except OSError:
                    pass
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                errors.append(dict(path=new_rel, error=str(exc)))
        if not errors:
            db.execute('UPDATE near_groups SET decision=? WHERE output_root=? AND group_id=?',
                       (payload.get('previous_decision'), key, payload.get('group_id')))
        return dict(errors=errors)

    def undo_last(self, output_folder, cancel_event=None):
        output = self.validate_paths([], output_folder)
        key = self._output_key(output)
        with self._exclusive(), self._connect() as db:
            row = db.execute('SELECT id,kind,payload,label FROM action_journal WHERE output_root=? AND undone=0 '
                             'ORDER BY id DESC LIMIT 1', (key,)).fetchone()
            if row is None:
                return dict(undone=False, label='', errors=[])
            action_id, kind, raw, label = row
            report = dict(undone=False, label=label, errors=[])
            try:
                _cancelled(cancel_event)
                payload = json.loads(raw)
                if kind == 'favorite':
                    for digest, previous in payload['previous'].items():
                        db.execute('INSERT OR REPLACE INTO library_flags VALUES(?,?,?)', (key, digest, int(bool(previous))))
                elif kind == 'people':
                    allowed = {r[0] for r in db.execute('SELECT id FROM family_members')}
                    for digest, previous in payload['previous'].items():
                        if previous is None:
                            db.execute('DELETE FROM photo_people_overrides WHERE output_root=? AND file_hash=?', (key, digest))
                        else:
                            db.execute('INSERT OR REPLACE INTO photo_people_overrides VALUES(?,?,?,?)',
                                       (key, digest, json.dumps([x for x in previous if x in allowed]), time.time()))
                        db.execute('DELETE FROM family_matches WHERE output_root=? AND file_hash=?', (key, digest))
                        for match in payload.get('matches', {}).get(digest, []):
                            if match['member_id'] in allowed:
                                db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)',
                                           (key, digest, match['member_id'], float(match['score'])))
                elif kind == 'near_duplicate':
                    report['errors'] = self._undo_near_action(db, output, payload, cancel_event)['errors']
                elif kind == 'category_change':
                    report['errors'] = self._undo_category_change(db, output, payload, cancel_event)['errors']
                elif kind == 'description':
                    report['errors'] = self._undo_description_action(db, output, payload)['errors']
                elif kind in ('rename', 'album_cover'):
                    report['errors'] = self._undo_v15_action(db, output, kind, payload, cancel_event)['errors']
                elif kind == 'move':
                    report['errors'] = self._undo_move_action(db, output, payload, cancel_event)['errors']
                elif kind == 'new_person':
                    report['errors'] = self._undo_new_person(db, output, payload)['errors']
                elif kind == 'people_merge':
                    report['errors'] = self._undo_people_merge(db, output, payload)['errors']
                elif kind == 'person_faces':
                    report['errors'] = self._undo_person_faces(db, output, payload)['errors']
                elif kind in ('learning_auto', 'learning_review', 'learning_album'):
                    report['errors'] = self._undo_learning_action(db, output, kind, payload, cancel_event)['errors']
                else:
                    raise ValueError('This saved action cannot be undone by this version.')
                if not report['errors']:
                    db.execute('UPDATE action_journal SET undone=1 WHERE id=?', (action_id,))
                    report['undone'] = True
            except ScanCancelled:
                report['errors'].append(dict(path='', error='Undo was cancelled. Completed restorations are kept; retry Undo for the rest.'))
            except (OSError, ValueError, TypeError, KeyError, sqlite3.DatabaseError) as exc:
                report['errors'].append(dict(path='', error=str(exc)))
            return report
# END V1_4 LIBRARY FEATURES


# BEGIN V1_5 VISUAL FEATURES
class VisualIntelligenceFeatures:
    """Selective native Florence captions, verified concepts, and photo search.

    Generated words are proposals, not supervised category training. All expensive
    methods run under the engine's operation lock; reading cached captions is cheap.
    """

    CAPTION_MODEL = 'florence-community/Florence-2-base-ft'
    CAPTION_REVISION = '0b03b6f15a4a211370fb204aee4e7dd48887ea37'
    CAPTION_TASK = '<DETAILED_CAPTION>'
    MAX_AUTO_CAPTIONS = 12
    MAX_DISCOVERY_CAPTIONS = 48
    MAX_DYNAMIC_CONCEPTS = 512

    @property
    def caption_key(self):
        value = f'{self.CAPTION_MODEL}@{self.CAPTION_REVISION}|{self.CAPTION_TASK}|native-v1-96-beam3'
        return hashlib.sha256(value.encode()).hexdigest()

    def _initialize_visual_database(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS photo_captions (
                file_hash TEXT NOT NULL, caption_key TEXT NOT NULL, text TEXT NOT NULL,
                concepts TEXT NOT NULL DEFAULT '[]', created REAL NOT NULL,
                PRIMARY KEY(file_hash,caption_key));
            CREATE TABLE IF NOT EXISTS description_overrides (
                output_root TEXT NOT NULL, file_hash TEXT NOT NULL, text TEXT NOT NULL,
                updated REAL NOT NULL, PRIMARY KEY(output_root,file_hash));
            CREATE TABLE IF NOT EXISTS discovered_concepts (
                model_key TEXT NOT NULL, file_hash TEXT NOT NULL, phrase TEXT NOT NULL,
                score REAL NOT NULL, origin TEXT NOT NULL, updated REAL NOT NULL,
                PRIMARY KEY(model_key,file_hash,phrase));
            CREATE TABLE IF NOT EXISTS discovered_concept_vectors (
                model_key TEXT NOT NULL, phrase TEXT NOT NULL, dimension INTEGER NOT NULL,
                vector BLOB NOT NULL, PRIMARY KEY(model_key,phrase));
        ''')

    def _after_metadata_restore(self):
        self._dynamic_concepts_cache = None
        self._caption_error = ''
        self.last_search_errors = []

    def caption_status(self):
        """Describe readiness without importing a model or starting a download."""
        try:
            version = importlib.metadata.version('transformers')
            numbers = tuple(int(x) for x in re.findall(r'\d+', version)[:2])
            available = numbers >= (4, 56)
        except importlib.metadata.PackageNotFoundError:
            version, available = '', False
        error = getattr(self, '_caption_error', '')
        if not available and not error:
            error = 'Install caption support: python -m pip install "transformers==4.57.3"'
        # The default Hugging Face cache is reusable between application folders.
        downloaded = bool(getattr(self, '_caption_model', None) is not None)
        if not downloaded and available:
            try:
                from huggingface_hub import try_to_load_from_cache
                cached = try_to_load_from_cache(self.CAPTION_MODEL, 'model.safetensors', revision=self.CAPTION_REVISION)
                downloaded = isinstance(cached, str) and Path(cached).is_file()
            except (ImportError, OSError, ValueError):
                pass
        return dict(available=available, loaded=getattr(self, '_caption_model', None) is not None,
                    downloaded=downloaded, model='Florence-2 Base-ft', version=version,
                    device=getattr(self, '_caption_device', 'cpu'), error=error)

    def _park_caption_model(self):
        """Release GPU allocations before OpenCLIP needs the same small GPU."""
        model = getattr(self, '_caption_model', None)
        if model is not None and getattr(self, '_caption_device', 'cpu') == 'cuda':
            model.to('cpu')
            self._caption_device = 'cpu'
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    def _legacy_load_caption_model(self, event=None, force_cpu=False):
        _cancelled(event)
        try:
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
        except Exception as exc:
            raise RuntimeError('Caption support could not load. In your existing venv run: '
                               'python -m pip install "transformers==4.57.3". '
                               f'Details: {exc}') from exc
        self.torch = torch
        target = 'cuda' if not force_cpu and self.device_preference != 'cpu' and torch.cuda.is_available() else 'cpu'
        dtype = torch.float16 if target == 'cuda' else torch.float32
        if target == 'cuda' and self.model is not None and self.device == 'cuda':
            self.model.to('cpu')
            self.device = 'cpu'
            self._text_cache = None
            torch.cuda.empty_cache()
        if getattr(self, '_caption_model', None) is None:
            common = dict(revision=self.CAPTION_REVISION, trust_remote_code=False)
            # Native Transformers implementation: no downloaded Python code and
            # no accelerate/device_map/FlashAttention package requirement.
            processor = AutoProcessor.from_pretrained(self.CAPTION_MODEL, use_fast=False, **common)
            _cancelled(event)
            model = Florence2ForConditionalGeneration.from_pretrained(
                self.CAPTION_MODEL, use_safetensors=True, dtype=dtype,
                attn_implementation='eager', **common)
            _cancelled(event)
            self._caption_processor, self._caption_model = processor, model.eval()
        self._caption_model.to(device=target, dtype=dtype)
        self._caption_device, self._caption_dtype = target, dtype
        self._caption_error = ''
        return self._caption_model, self._caption_processor

    def _generate_caption(self, path, event=None):
        """One image at a time; cache only complete, stable, non-cancelled output."""
        from transformers import StoppingCriteria, StoppingCriteriaList
        class StopRequested(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return event is not None and event.is_set()
        before = self._fingerprint(path)
        for attempt in range(2):
            _cancelled(event)
            inputs = generated = None
            try:
                model, processor = self._load_caption_model(event, force_cpu=attempt == 1)
                with open_rgb(path) as image:
                    # Florence's processor performs its normal image resize.
                    inputs = processor(text=self.CAPTION_TASK, images=image, return_tensors='pt')
                inputs = {key: value.to(device=self._caption_device,
                          dtype=self._caption_dtype if value.is_floating_point() else value.dtype)
                          for key, value in inputs.items()}
                with self.torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=96, num_beams=3,
                                               do_sample=False, stopping_criteria=StoppingCriteriaList([StopRequested()]))
                _cancelled(event)
                decoded = processor.batch_decode(generated, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)[0]
                text = re.sub(r'<[^>]+>', '', str(decoded))
                text = re.sub(r'\s+', ' ', text).strip()
                if not text or len(text) > 4000:
                    raise RuntimeError('The caption model returned an empty or invalid description.')
                if self._fingerprint(path) != before:
                    raise OSError('The photo changed while being described. Refresh and retry.')
                return text
            except RuntimeError as exc:
                requested_cuda = (self.device_preference != 'cpu' and self.torch is not None
                                  and self.torch.cuda.is_available())
                if attempt or not requested_cuda or not self._is_oom(exc):
                    raise
                exc.__traceback__ = None
                inputs = generated = None
                # Allocation can fail inside .to('cuda') before the device flag
                # is assigned; move any partially transferred model back too.
                if getattr(self, '_caption_model', None) is not None:
                    self._caption_model.to('cpu')
                self._caption_device = 'cpu'
                self.torch.cuda.empty_cache()
                self._warn('GPU memory was full during captioning; retrying this description on CPU.')
            finally:
                inputs = generated = None
        raise RuntimeError('Caption generation could not finish.')

    @staticmethod
    def _caption_phrases(text):
        """Extract short candidate phrases without another language model/package.

        This intentionally small language filter is not an object vocabulary. New
        object words originate in the caption and must pass image/text checks.
        """
        text = re.sub(r'[^\w\s.,;:\-]', ' ', str(text).lower(), flags=re.UNICODE)
        seeing = r'(?:i|we)\s+(?:(?:can|could)\s+)?(?:also\s+)?see'
        text = re.sub(r'\b(?:in|on) this (?:image|picture|photo|photograph)\s+(?:' + seeing + r'|there is|there are)\b', '', text)
        text = re.sub(r'\b(?:this|the) (?:image|photo|picture|photograph) (?:shows|depicts|contains|features|is of)\b', '', text)
        text = re.sub(r'\b(?:there is|there are|' + seeing + r'|it appears to be|it is|they are)\b', '', text)
        boundaries = (r'\b(?:with|without|on|in|at|under|above|near|behind|beside|next to|surrounded by|'
                      r'featuring|holding|standing|sitting|playing|showing|shows|depicts|contains|wearing|'
                      r'against|around|looking|placed|arranged|resting|lying|positioned|set up|'
                      r'is|are|and|while|where|that|which|of)\b|[.,;:]')
        lead = {'a','an','the','this','that','these','those','some','several','many','few','various',
                'one','two','three','four','five','six','seven','eight','nine','ten','single','pair',
                'white','black','blue','red','green','yellow','brown','gray','grey','pink','orange','purple',
                'wooden','metal','metallic','plastic','colorful','coloured','colored','small','large','big',
                'little','long','short','round','square','rectangular','beautiful','old','new','open',
                'closed','close','up','top','bottom','left','right','front','side','back','blurry','clear'}
        generic = {'photo','photograph','picture','image','view','close up','background','foreground',
                   'scene','object','objects','something','item','items','area','surface','table','floor',
                   'wall','room','person','people','man','woman','men','women','boy','girl','it','them',
                   'pieces','piece','number','lot','group','set','text','time','distance','center','middle'}
        verbs = {'has','have','looks','seems','can','could','see','seen','says','sitting','standing',
                 'placed','shown','wearing','taken','may','might','appears','would','probably'}
        phrases = []
        for part in re.split(boundaries, text):
            words = [w for w in part.strip().split() if w and w not in {'very','quite','also'}]
            while words and words[0] in lead:
                words.pop(0)
            while words and words[-1] in {'a','an','the','to','by','for','from','its','his','her','their'}:
                words.pop()
            if not words or len(words) > 5 or any(w in verbs or w.isdigit() for w in words):
                continue
            phrase = ' '.join(words).strip(' -')
            if phrase in generic or len(phrase) < 3 or len(phrase) > 60 or any(c in phrase for c in '/\\:'):
                continue
            if phrase not in phrases:
                phrases.append(phrase)
        return phrases[:8]

    def _encode_discovered_phrases(self, db, phrases, event=None):
        phrases = list(dict.fromkeys(phrases))
        result, missing = {}, []
        for phrase in phrases:
            row = db.execute('SELECT dimension,vector FROM discovered_concept_vectors WHERE model_key=? AND phrase=?',
                             (self.model_key, phrase)).fetchone()
            if row:
                try:
                    vector = np.frombuffer(row[1], dtype='<f4').copy()
                    if vector.size == row[0] and (not self._embedding_dim or vector.size == self._embedding_dim) and np.isfinite(vector).all() and abs(float(np.linalg.norm(vector)) - 1) < .01:
                        result[phrase] = vector
                        continue
                except (TypeError, ValueError):
                    pass
            missing.append(phrase)
        if missing:
            self._park_caption_model()
            self.load_model(self.device_preference)
        for offset in range(0, len(missing), 8):
            _cancelled(event)
            batch = missing[offset:offset + 8]
            prompts = [prompt for phrase in batch for prompt in
                       (f'a photo of {phrase}', f'a photograph showing {phrase}')]
            try:
                with self._inference_context(), self._amp_context():
                    tokens = self.tokenizer(prompts).to(self.device)
                    vectors = self.model.encode_text(tokens).float()
                    vectors /= vectors.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    values = vectors.cpu().numpy().astype(np.float32).reshape(len(batch), 2, -1).mean(axis=1)
            except RuntimeError as exc:
                if self.device != 'cuda' or not self._is_oom(exc):
                    raise
                exc.__traceback__ = None
                tokens = vectors = None
                self._use_cpu('GPU memory was full while verifying descriptions; using CPU.')
                with self._inference_context():
                    tokens = self.tokenizer(prompts).to('cpu')
                    vectors = self.model.encode_text(tokens).float()
                    vectors /= vectors.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    values = vectors.cpu().numpy().astype(np.float32).reshape(len(batch), 2, -1).mean(axis=1)
            for phrase, vector in zip(batch, values):
                norm = float(np.linalg.norm(vector))
                if not np.isfinite(vector).all() or norm <= 1e-8:
                    raise RuntimeError('Invalid concept verification embedding.')
                vector = np.asarray(vector / norm, dtype='<f4')
                result[phrase] = vector
                db.execute('INSERT OR REPLACE INTO discovered_concept_vectors VALUES(?,?,?,?)',
                           (self.model_key, phrase, vector.size, vector.tobytes()))
            db.commit()
        return result

    def _verify_caption_concepts(self, db, records, event=None, progress=None):
        proposed = {row['file_hash']: self._caption_phrases(row['text']) for row in records}
        phrases = list(dict.fromkeys(p for values in proposed.values() for p in values))
        if not phrases:
            return 0
        encoded = self._encode_discovered_phrases(db, phrases, event)
        accepted = 0
        for index, row in enumerate(records):
            _cancelled(event)
            digest = row['file_hash']
            vector = self._cached_embedding(db, digest)
            if vector is None:
                continue
            scored = sorted(((float(vector @ encoded[p]), p) for p in proposed[digest]), reverse=True)
            # A descriptive sentence alone is insufficient evidence. Require a
            # direct image/text score and keep only nearby leading candidates.
            chosen = [(score, phrase) for score, phrase in scored[:3]
                      if score >= .24 and score >= scored[0][0] - .055]
            db.execute('DELETE FROM discovered_concepts WHERE model_key=? AND file_hash=?', (self.model_key, digest))
            for score, phrase in chosen:
                db.execute('INSERT OR REPLACE INTO discovered_concepts VALUES(?,?,?,?,?,?)',
                           (self.model_key, digest, phrase, score, row.get('source', 'ai'), time.time()))
                accepted += 1
            if row.get('source', 'ai') == 'ai':
                db.execute('UPDATE photo_captions SET concepts=? WHERE file_hash=? AND caption_key=?',
                           (json.dumps([phrase for _, phrase in chosen]), digest, self.caption_key))
            db.commit()
            if progress:
                progress(index + 1, len(records), 'Checking generated concepts against the photos')
        self._dynamic_concepts_cache = None
        return accepted

    def _concept_embeddings(self, event=None):
        """Keep the original fast vocabulary and add only image-verified concepts."""
        names, base = self._base_concept_embeddings(event)
        existing = {name.casefold() for name in names}
        with self._connect() as db:
            rows = db.execute('SELECT phrase,COUNT(DISTINCT file_hash),MAX(updated) FROM discovered_concepts '
                              'WHERE model_key=? GROUP BY phrase ORDER BY COUNT(DISTINCT file_hash) DESC, '
                              'MAX(updated) DESC,phrase LIMIT ?', (self.model_key, self.MAX_DYNAMIC_CONCEPTS)).fetchall()
            phrases = [r[0] for r in rows if r[0].casefold() not in existing]
            # User-created categories are explicit, useful semantic descriptions.
            for name in self.categories:
                phrase = name.replace('_', ' ').strip()
                if phrase.casefold() not in existing and phrase not in phrases:
                    phrases.append(phrase)
            if not phrases:
                return names, base
            phrases = sorted(phrases[:self.MAX_DYNAMIC_CONCEPTS], key=str.casefold)
            cache = getattr(self, '_dynamic_concepts_cache', None)
            key = (self.model_key, tuple(phrases))
            if cache and cache[0] == key:
                extra = cache[1]
            else:
                encoded = self._encode_discovered_phrases(db, phrases, event)
                extra = np.asarray([encoded[p] for p in phrases], dtype=np.float32)
                self._dynamic_concepts_cache = key, extra
        if extra.shape[1] != base.shape[1]:
            raise ValueError('Dynamic concept dimensions do not match the current image model.')
        return list(names) + [p.title() for p in phrases], np.concatenate((base, extra), axis=0)

    def get_photo_descriptions(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        result = {}
        with self._connect() as db:
            rows = self._visible_records(db, output)
            captions = {r[0]: r[1:] for r in db.execute('SELECT file_hash,text,concepts,created FROM photo_captions WHERE caption_key=?', (self.caption_key,))}
            overrides = {r[0]: r[1:] for r in db.execute('SELECT file_hash,text,updated FROM description_overrides WHERE output_root=?', (self._output_key(output),))}
            concepts = {}
            for digest, phrase in db.execute('SELECT file_hash,phrase FROM discovered_concepts WHERE model_key=? ORDER BY score DESC', (self.model_key,)):
                concepts.setdefault(digest, []).append(phrase)
            for row in rows:
                digest = row['file_hash']
                if digest in overrides:
                    text, updated = overrides[digest]
                    source = 'user'
                    labels = concepts.get(digest, [])
                elif digest in captions:
                    text, raw, updated = captions[digest]
                    source = 'ai'
                    try:
                        labels = json.loads(raw)
                    except (TypeError, ValueError):
                        labels = []
                else:
                    continue
                result[row['path']] = dict(text=text, source=source, concepts=labels, updated_at=float(updated))
        return result

    def _describe_records(self, db, output, records, event=None, progress=None):
        report = dict(described=0, cached=0, errors=[], cancelled=False, concepts_verified=0)
        verify = []
        records = list({row['file_hash']: row for row in records}.values())
        try:
            # Complete image indexing before swapping models on a 4 GB GPU.
            indexed = []
            for row in records:
                _cancelled(event)
                try:
                    if self._cached_embedding(db, row['file_hash']) is None:
                        if self.model is None:
                            self.load_model(self.device_preference)
                        vector = self.get_image_embedding(row['path'])
                        if self.get_file_hash(row['path'], event) != row['file_hash']:
                            raise OSError('The photo changed while preparing its description.')
                        self._save_embedding(db, row['file_hash'], vector)
                    indexed.append(row)
                except ScanCancelled:
                    raise
                except Exception as exc:
                    report['errors'].append(dict(path=row['path'], stage='index', error=str(exc)))
                    if isinstance(exc, (ImportError, RuntimeError)):
                        break
            records = indexed
            for index, row in enumerate(records):
                _cancelled(event)
                digest = row['file_hash']
                manual = db.execute('SELECT text FROM description_overrides WHERE output_root=? AND file_hash=?',
                                    (self._output_key(output), digest)).fetchone()
                cached = db.execute('SELECT text FROM photo_captions WHERE file_hash=? AND caption_key=?',
                                    (digest, self.caption_key)).fetchone()
                if progress:
                    progress(index, len(records), 'Describing photos; first use downloads Florence-2 (about 470 MB)')
                try:
                    if self.get_file_hash(row['path'], event) != digest:
                        raise OSError('This output photo changed. Refresh its index and retry.')
                    if manual or cached:
                        text = manual[0] if manual else cached[0]
                        source = 'user' if manual else 'ai'
                        report['cached'] += 1
                    else:
                        text = self._generate_caption(row['path'], event)
                        if self.get_file_hash(row['path'], event) != digest:
                            raise OSError('The photo changed while being described.')
                        db.execute('INSERT OR REPLACE INTO photo_captions VALUES(?,?,?,?,?)',
                                   (digest, self.caption_key, text, '[]', time.time()))
                        db.commit()
                        source = 'ai'
                        report['described'] += 1
                    verify.append(dict(row, text=text, source=source))
                except ScanCancelled:
                    raise
                except Exception as exc:
                    report['errors'].append(dict(path=row['path'], stage='caption', error=str(exc)))
                    self._caption_error = str(exc)
                    self.logger.warning('Description failed for %s: %s', row['path'], exc)
                    if isinstance(exc, (ImportError, RuntimeError)):
                        # A missing model/dependency should fail once, not 48 times.
                        break
                if progress:
                    progress(index + 1, len(records), 'Descriptions saved locally')
            if verify:
                self._park_caption_model()
                try:
                    report['concepts_verified'] = self._verify_caption_concepts(db, verify, event, progress)
                except ScanCancelled:
                    raise
                except Exception as exc:
                    report['errors'].append(dict(path='', stage='concept verification', error=str(exc)))
                    self.logger.warning('Description concept verification failed: %s', exc)
        except ScanCancelled:
            report['cancelled'] = True
        finally:
            self._park_caption_model()
        return report

    def describe_photos(self, output_folder, paths, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            records = self._selected_records(db, output, paths)
            return self._describe_records(db, output, records, cancel_event, progress_callback)

    def set_photo_description(self, output_folder, path, text):
        output = self.validate_paths([], output_folder)
        if not isinstance(text, str) or len(text) > 2000 or any(ord(c) < 32 and c not in '\n\t' for c in text):
            raise ValueError('Use a description of at most 2,000 characters.')
        text = text.strip()
        with self._exclusive(), self._connect() as db:
            record = self._selected_records(db, output, [path])[0]
            digest, key = record['file_hash'], self._output_key(output)
            old = db.execute('SELECT text FROM description_overrides WHERE output_root=? AND file_hash=?', (key, digest)).fetchone()
            previous = old[0] if old else None
            if (text or None) == previous:
                return dict(updated=0, errors=[])
            if text:
                db.execute('INSERT OR REPLACE INTO description_overrides VALUES(?,?,?,?)', (key, digest, text, time.time()))
            else:
                db.execute('DELETE FROM description_overrides WHERE output_root=? AND file_hash=?', (key, digest))
            self._invalidate_description_evidence(db, output, digest)
            self._record_action(db, output, 'description', dict(file_hash=digest, previous=previous,
                                                             label='Edit photo description'))
            db.commit()
            # Editing stays fast/offline; Analyze/Describe verifies the new words.
            return dict(updated=1, errors=[])

    def _invalidate_description_evidence(self, db, output, digest):
        # An edit/Undo must not keep presenting verified words from another
        # description. Reverification is explicit or part of the next analysis.
        db.execute('DELETE FROM discovered_concepts WHERE model_key=? AND file_hash=?', (self.model_key, digest))
        db.execute('UPDATE photo_captions SET concepts=? WHERE file_hash=? AND caption_key=?',
                   ('[]', digest, self.caption_key))
        db.execute('DELETE FROM cluster_names WHERE output_root=?', (self._output_key(output),))
        self._dynamic_concepts_cache = None

    def _undo_description_action(self, db, output, payload):
        key, digest = self._output_key(output), payload['file_hash']
        if payload.get('previous') is None:
            db.execute('DELETE FROM description_overrides WHERE output_root=? AND file_hash=?', (key, digest))
        else:
            db.execute('INSERT OR REPLACE INTO description_overrides VALUES(?,?,?,?)',
                       (key, digest, payload['previous'], time.time()))
        self._invalidate_description_evidence(db, output, digest)
        return dict(errors=[])

    def _analysis_candidates(self, db, output, only_weak=True):
        groups = self.get_discovered_clusters(output)
        suggestions = self.get_cluster_suggestions(output, groups)
        tracked = {str(Path(r['path']).resolve()): r for r in self._visible_records(db, output)}
        batches = []
        for group, paths in groups.items():
            if only_weak and group != UNCATEGORIZED and any(s.get('level') == 'strong' for s in suggestions.get(group, [])):
                continue
            members = [tracked[str(Path(p).resolve())] for p in paths if str(Path(p).resolve()) in tracked]
            if not members:
                continue
            if group == UNCATEGORIZED:
                # Each singleton is a separate discovery needing its own evidence.
                batches.extend([[m] for m in members])
                continue
            embedded = [(m, self._cached_embedding(db, m['file_hash'])) for m in members]
            usable = [(m, v) for m, v in embedded if v is not None]
            if usable:
                matrix = np.asarray([v for _, v in usable], dtype=np.float32)
                centroid = matrix.mean(axis=0)
                centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
                center = int(np.argmax(matrix @ centroid))
                chosen = [center]
                # Include different appearances instead of only three near-identical centers.
                while len(chosen) < min(3, len(usable)):
                    nearest = (matrix @ matrix[chosen].T).max(axis=1)
                    nearest[chosen] = 2.0
                    chosen.append(int(np.argmin(nearest)))
                representatives = [usable[i][0] for i in chosen]
            else:
                representatives = members[:3]
            batches.append(representatives)
        pending, cached, seen = [], [], set()
        # Round-robin gives every discovery a representative before extras.
        for index in range(3):
            for batch in batches:
                if index >= len(batch):
                    continue
                row = batch[index]
                digest = row['file_hash']
                if digest in seen:
                    continue
                seen.add(digest)
                found = db.execute('SELECT 1 FROM photo_captions WHERE file_hash=? AND caption_key=?', (digest, self.caption_key)).fetchone()
                manual = db.execute('SELECT 1 FROM description_overrides WHERE output_root=? AND file_hash=?', (self._output_key(output), digest)).fetchone()
                (cached if found or manual else pending).append(row)
        return pending, cached

    def _analyze_discoveries(self, output, event=None, progress=None, budget=48, only_weak=True, group_settings=None):
        report = dict(described=0, cached=0, errors=[], cancelled=False, concepts_verified=0,
                      caption_remaining=0, caption_regrouped=0)
        if sum(map(len, self.get_discovered_clusters(output).values())) > MAX_CLUSTER_IMAGES:
            report['errors'].append(dict(path=str(output), error='Discovery analysis is limited to 5,000 photos.'))
            return report
        with self._connect() as db:
            pending, cached = self._analysis_candidates(db, output, only_weak)
            selected = pending[:max(0, int(budget))]
            # Cached representatives still permit regrouping after a prior cancellation.
            selected += cached[:self.MAX_DISCOVERY_CAPTIONS]
            if not selected:
                return report
            report.update(self._describe_records(db, output, selected, event, progress))
            report['caption_remaining'] = max(0, len(pending) - report['described'])
        if report['cancelled'] or (report['errors'] and not report['concepts_verified']):
            return report
        if report['concepts_verified']:
            _cancelled(event)
            # Keep the established hybrid thresholds; new verified concepts fill
            # missing evidence. Named albums and family folders are never regrouped.
            regrouped = self._regroup_others(output, group_settings or self.clustering_options(), event, progress)
            report['caption_regrouped'] = int(regrouped.get('regrouped', 0))
            report['cluster_errors'] = regrouped.get('cluster_errors', [])
            report['naming_errors'] = regrouped.get('naming_errors', [])
            report['clusters_named'] = regrouped.get('clusters_named', 0)
        return report

    def analyze_discoveries(self, output_folder, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        with self._exclusive():
            self._run_warnings = []
            try:
                report = self._analyze_discoveries(output, cancel_event, progress_callback,
                                                  budget=self.MAX_DISCOVERY_CAPTIONS, only_weak=False)
            except ScanCancelled:
                report = dict(described=0, cached=0, errors=[], cancelled=True, caption_remaining=0)
            if not report.get('cancelled'):
                faces = self._safe_discovery_people(output, event=cancel_event, progress=progress_callback,
                                                        budget=self.AUTO_FACE_DISCOVERY_LIMIT)
                for name in ('face_photos_checked', 'face_cache_hits', 'face_remaining'):
                    report[name] = faces.get(name, 0)
                report['face_discovery_errors'] = faces.get('errors', [])
                report['cancelled'] = bool(faces.get('cancelled'))
            report['warnings'] = list(self._run_warnings)
            return report

    def find_similar_images(self, output_folder, path, cancel_event=None, progress_callback=None):
        """Rank visual/semantic neighbors, without making duplicate decisions."""
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            seed = self._selected_records(db, output, [path])[0]
            records = self._visible_records(db, output)
            if len(records) > MAX_SCAN_IMAGES:
                raise ValueError('Similar-photo search supports up to 5,000 library photos.')
            self.last_search_errors = []
            vector = self._cached_embedding(db, seed['file_hash'])
            if vector is None:
                self.load_model(self.device_preference)
                vector = self.get_image_embedding(seed['path'])
                if self.get_file_hash(seed['path'], cancel_event) != seed['file_hash']:
                    raise OSError('The selected photo changed while indexing it.')
                self._save_embedding(db, seed['file_hash'], vector)
            matches = []
            for index, row in enumerate(records):
                _cancelled(cancel_event)
                if Path(row['path']).resolve() == Path(seed['path']).resolve():
                    continue
                try:
                    digest = self.get_file_hash(row['path'], cancel_event)
                    if digest != row['file_hash']:
                        raise OSError('Output changed; refresh its index before searching.')
                    other = self._cached_embedding(db, digest)
                    if other is None:
                        self.load_model(self.device_preference)
                        other = self.get_image_embedding(row['path'])
                        if self.get_file_hash(row['path'], cancel_event) != digest:
                            raise OSError('Output changed during search indexing.')
                        self._save_embedding(db, digest, other)
                    matches.append(dict(path=row['path'], score=float(vector @ other)))
                except ScanCancelled:
                    raise
                except (OSError, ValueError, RuntimeError) as exc:
                    self.last_search_errors.append(dict(path=row['path'], error=str(exc)))
                if progress_callback:
                    progress_callback(index + 1, len(records), 'Finding related photographs')
            return sorted(matches, key=lambda r: (-r['score'], r['path'].casefold()))

# END V1_5 VISUAL FEATURES

# BEGIN V1_5 PHOTO MANAGEMENT
class PhotoManagementFeatures:
    """Managed photo names, album covers, exports and metadata snapshots."""

    def _initialize_photo_management_database(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS album_covers (
                output_root TEXT NOT NULL, album_key TEXT NOT NULL, relative_path TEXT NOT NULL,
                file_hash TEXT NOT NULL, updated REAL NOT NULL,
                PRIMARY KEY(output_root,album_key));
            CREATE TABLE IF NOT EXISTS rename_moves (
                run_id TEXT NOT NULL, ordinal INTEGER NOT NULL, output_root TEXT NOT NULL,
                old_relative TEXT NOT NULL, new_relative TEXT NOT NULL, stage_relative TEXT NOT NULL,
                file_hash TEXT NOT NULL, state TEXT NOT NULL,
                PRIMARY KEY(run_id,ordinal));
            CREATE TABLE IF NOT EXISTS activity_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, output_root TEXT NOT NULL,
                kind TEXT NOT NULL, label TEXT NOT NULL, created REAL NOT NULL,
                details TEXT NOT NULL);
        ''')

    @staticmethod
    def _photo_stem(value):
        import unicodedata
        if not isinstance(value, str):
            raise ValueError('Enter a filename.')
        value = unicodedata.normalize('NFC', value)
        if (not value or not value.strip() or value != value.strip() or value.endswith('.')
                or value.startswith('.') or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in value)):
            raise ValueError('Use a name without leading/trailing spaces, a leading/trailing dot, or <>:"/\\|?* characters.')
        if re.fullmatch(r'(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?', value, re.IGNORECASE):
            raise ValueError('That filename is reserved by Windows. Choose another name.')
        try:
            units = len(value.encode('utf-16-le')) // 2
        except UnicodeError as exc:
            raise ValueError('The filename contains invalid Unicode text.') from exc
        if units > 200:
            raise ValueError('The filename is too long; use at most 200 characters.')
        return value

    @staticmethod
    def _name_key(value):
        import unicodedata
        return unicodedata.normalize('NFC', str(value)).casefold()

    def _management_records(self, db, output, paths, event=None):
        output = Path(output).resolve()
        selected = list(dict.fromkeys(str(Path(p).expanduser().absolute()) for p in paths))
        if not selected or len(selected) > MAX_SCAN_IMAGES:
            raise ValueError(f'Select between 1 and {MAX_SCAN_IMAGES:,} photos.')
        records = []
        for value in selected:
            _cancelled(event)
            path = Path(value)
            try:
                relative = path.relative_to(output).as_posix()
            except ValueError as exc:
                raise ValueError('Only organized copies in this library can be changed.') from exc
            actual = self._safe_tracked_path(output, relative)
            if (actual is None or not self._visible_relative(relative)
                    or actual.suffix.lower() not in VALID_EXTENSIONS):
                raise ValueError('A selected organized photo is missing or unavailable.')
            before = self._fingerprint(actual)
            digest = self.get_file_hash(actual, event)
            if self._fingerprint(actual) != before:
                raise OSError('A selected photo changed while being read. Refresh and try again.')
            self._record_output(db, output, digest, actual, canonical=False)
            records.append(dict(path=str(actual), relative=relative, file_hash=digest, fingerprint=before))
        return records

    def preview_rename(self, output_folder, paths, stem=None, prefix=None, start=1, padding=3,
                       cancel_event=None):
        """Prepare exact names; applying requires the private, short-lived token."""
        output = self.validate_paths([], output_folder)
        if (stem is None) == (prefix is None):
            raise ValueError('Supply one filename or a bulk prefix, not both.')
        if isinstance(start, bool) or isinstance(padding, bool):
            raise ValueError('Use whole numbers for numbering.')
        try:
            number, width = int(start), int(padding)
            if float(start) != number or float(padding) != width:
                raise ValueError()
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('Use whole numbers for numbering.') from exc
        if not 0 <= number <= 9_999_999 or not 1 <= width <= 8:
            raise ValueError('Start numbering between 0 and 9,999,999; padding must be 1–8.')
        value = self._photo_stem(stem if stem is not None else prefix)
        with self._exclusive(), self._connect() as db:
            records = self._management_records(db, output, paths, cancel_event)
            if stem is not None and len(records) != 1:
                raise ValueError('Use numbered bulk renaming for more than one photo.')
            occupied, items = {}, []
            for index, record in enumerate(records):
                path = Path(record['path'])
                parent_key = str(path.parent)
                if parent_key not in occupied:
                    occupied[parent_key] = {}
                    for entry in path.parent.iterdir():
                        occupied[parent_key].setdefault(self._name_key(entry.name), set()).add(entry.name)
                directory_names = occupied[parent_key]
                base = value if stem is not None else f'{value}_{number + index:0{width}d}'
                candidate = base + path.suffix
                counter = 1
                while True:
                    names = directory_names.get(self._name_key(candidate), set())
                    if not names or names == {path.name}:
                        break
                    candidate = f'{base}_{counter}{path.suffix}'
                    counter += 1
                if len(candidate.encode('utf-16-le')) // 2 > 240:
                    raise ValueError('A resulting filename is too long. Shorten the name or prefix.')
                directory_names.setdefault(self._name_key(candidate), set()).add(candidate)
                record = dict(record, old_name=path.name, new_name=candidate,
                              new_relative=(path.parent / candidate).relative_to(output).as_posix(),
                              changed=candidate != path.name)
                items.append(record)
            plans = getattr(self, '_rename_previews', {})
            now = time.monotonic()
            plans = {k: v for k, v in plans.items() if now - v['created'] <= 600}
            while len(plans) >= 8:
                plans.pop(next(iter(plans)))
            token = uuid.uuid4().hex
            plans[token] = dict(output=self._output_key(output), created=now, items=items)
            self._rename_previews = plans
        return dict(token=token, count=len(items), changed=sum(r['changed'] for r in items),
                    items=[dict(path=r['path'], old_name=r['old_name'], new_name=r['new_name'],
                                changed=r['changed']) for r in items])

    def _exact_managed_path(self, output, relative):
        """Use actual filename case even on case-insensitive Windows filesystems."""
        path = self._safe_tracked_path(output, relative)
        if path is None:
            return None
        for entry in path.parent.iterdir():
            if entry.name == Path(relative).name and not entry.is_symlink() and entry.is_file():
                return entry
        return None

    @staticmethod
    def _rename_reservation(run_id):
        return ('SmartSort rename reservation\n' + run_id).encode('ascii')

    def _clear_rename_reservation(self, output, relative, run_id):
        path = self._exact_managed_path(output, relative)
        if path is None:
            return False
        marker = self._rename_reservation(run_id)
        try:
            if path.stat().st_size == len(marker) and path.read_bytes() == marker:
                _retry_io(lambda: path.unlink())
                return True
        except OSError:
            pass
        return False

    def _rename_entry(self, db, output, source, destination, digest, run_id, event=None):
        """Atomic directory-entry move, claiming a new name without overwriting files."""
        output, source, destination = Path(output).resolve(), Path(source), Path(destination)
        old_rel = source.absolute().relative_to(output).as_posix()
        new_rel = destination.absolute().relative_to(output).as_posix()
        if source.is_symlink() or self._safe_tracked_path(output, old_rel) is None:
            raise ValueError('The organized photo is no longer a regular file.')
        parent = self._subdirectory(output, list(destination.parent.relative_to(output).parts))
        parent.mkdir(parents=True, exist_ok=True)
        for entry in parent.iterdir():
            if self._name_key(entry.name) == self._name_key(destination.name):
                raise FileExistsError(f'The filename is now occupied: {destination.name}. Preview again.')
        before = self._fingerprint(source)
        if self.get_file_hash(source, event) != digest or self._fingerprint(source) != before:
            raise OSError('The photo changed after the rename preview. Refresh and preview again.')
        marker = self._rename_reservation(run_id)
        claimed = False
        try:
            _cancelled(event)
            with destination.open('xb') as claim:
                claim.write(marker)
                claim.flush()
                os.fsync(claim.fileno())
            claimed = True
            _cancelled(event)
            if self._fingerprint(source) != before:
                raise OSError('The photo changed during renaming; its current copy was preserved.')
            _retry_io(lambda: os.replace(source, destination), event)
            claimed = False
            self._move_tracking(db, output, source, destination, digest)
            return destination
        finally:
            if claimed:
                self._clear_rename_reservation(output, new_rel, run_id)

    def rename_photos(self, output_folder, token, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        plan = getattr(self, '_rename_previews', {}).get(str(token))
        if (plan is None or plan['output'] != self._output_key(output)
                or time.monotonic() - plan['created'] > 600):
            raise ValueError('This rename preview expired. Preview the names again.')
        report = dict(renamed=0, unchanged=0, errors=[], cancelled=False)
        with self._exclusive(), self._connect() as db:
            _cancelled(cancel_event)
            # Validate every member before starting. Filename occupation is also
            # checked again immediately before the atomic final move.
            changed = []
            for item in plan['items']:
                _cancelled(cancel_event)
                source = self._exact_managed_path(output, item['relative'])
                if (source is None or self._fingerprint(source) != item['fingerprint']
                        or self.get_file_hash(source, cancel_event) != item['file_hash']):
                    raise ValueError('A photo changed since the preview. Preview again before renaming.')
                if not item['changed']:
                    report['unchanged'] += 1
                    continue
                for entry in source.parent.iterdir():
                    if (entry.name != source.name
                            and self._name_key(entry.name) == self._name_key(item['new_name'])):
                        raise FileExistsError('A planned name became occupied. Preview again before renaming.')
                changed.append(item)
            self._rename_previews.pop(str(token), None)
            if not changed:
                return report
            run_id = uuid.uuid4().hex
            for ordinal, item in enumerate(changed):
                stage_rel = f'.smartsort_rename/{run_id}/{ordinal:05d}{Path(item["path"]).suffix}'
                db.execute('INSERT INTO rename_moves VALUES(?,?,?,?,?,?,?,?)',
                           (run_id, ordinal, self._output_key(output), item['relative'], item['new_relative'],
                            stage_rel, item['file_hash'], 'planned'))
            self._record_action(db, output, 'rename', dict(run_id=run_id, count=len(changed),
                                label=f'Rename {len(changed)} photo(s)'))
            db.commit()
            try:
                for ordinal, item in enumerate(changed):
                    _cancelled(cancel_event)
                    stage_rel = f'.smartsort_rename/{run_id}/{ordinal:05d}{Path(item["path"]).suffix}'
                    source, stage, destination = Path(item['path']), output / stage_rel, output / item['new_relative']
                    try:
                        self._rename_entry(db, output, source, stage, item['file_hash'], run_id, cancel_event)
                        db.execute('UPDATE rename_moves SET state=? WHERE run_id=? AND ordinal=?', ('staged', run_id, ordinal))
                        db.commit()
                        self._rename_entry(db, output, stage, destination, item['file_hash'], run_id, cancel_event)
                        db.execute('UPDATE rename_moves SET state=? WHERE run_id=? AND ordinal=?', ('done', run_id, ordinal))
                        db.commit()
                        report['renamed'] += 1
                    except ScanCancelled:
                        raise
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        report['errors'].append(dict(path=item['path'], error=str(exc)))
                        # Restore a staged file immediately when possible. Undo
                        # retains the journal entry if a lock prevents restoration.
                        if self._exact_managed_path(output, stage_rel) is not None:
                            try:
                                self._clear_rename_reservation(output, item['relative'], run_id)
                                self._rename_entry(db, output, stage, source, item['file_hash'], run_id)
                                db.execute('UPDATE rename_moves SET state=? WHERE run_id=? AND ordinal=?', ('restored', run_id, ordinal))
                                db.commit()
                            except (OSError, ValueError, sqlite3.DatabaseError):
                                self._warn('A renamed photo is retained in recovery. Use Undo after closing applications using the file.')
                    if progress_callback:
                        progress_callback(ordinal + 1, len(changed), 'Renaming organized copies')
            except ScanCancelled:
                report['cancelled'] = True
            finally:
                # Restore the current staged entry on cancellation too. Never
                # cancel this brief repair; leaving its bytes recoverable wins.
                rows = db.execute("SELECT ordinal,old_relative,new_relative,stage_relative,file_hash FROM rename_moves "
                                  "WHERE run_id=? AND state<>'done'", (run_id,)).fetchall()
                for ordinal, old_rel, new_rel, stage_rel, digest in rows:
                    if self._exact_managed_path(output, stage_rel) is not None:
                        try:
                            self._clear_rename_reservation(output, old_rel, run_id)
                            self._rename_entry(db, output, output / stage_rel, output / old_rel, digest, run_id)
                            db.execute('UPDATE rename_moves SET state=? WHERE run_id=? AND ordinal=?', ('restored', run_id, ordinal))
                            db.commit()
                        except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                            report['errors'].append(dict(path=old_rel, error='Recovery is retained; use Undo: ' + str(exc)))
                try:
                    (output / '.smartsort_rename' / run_id).rmdir()
                except OSError:
                    pass
        return report

    def _undo_rename(self, db, output, payload, event=None):
        run_id = str(payload.get('run_id', ''))
        if not re.fullmatch(r'[0-9a-f]{32}', run_id):
            raise ValueError('Invalid saved rename action.')
        rows = db.execute('SELECT ordinal,old_relative,new_relative,stage_relative,file_hash,state '
                          'FROM rename_moves WHERE run_id=? AND output_root=? ORDER BY ordinal DESC',
                          (run_id, self._output_key(output))).fetchall()
        errors = []
        for ordinal, old_rel, new_rel, stage_rel, digest, state in rows:
            _cancelled(event)
            try:
                if not self._visible_relative(old_rel) or not self._visible_relative(new_rel):
                    raise ValueError('Invalid saved rename destination.')
                if not stage_rel.startswith(f'.smartsort_rename/{run_id}/'):
                    raise ValueError('Invalid rename recovery path.')
                self._clear_rename_reservation(output, old_rel, run_id)
                self._clear_rename_reservation(output, new_rel, run_id)
                self._clear_rename_reservation(output, stage_rel, run_id)
                old = self._exact_managed_path(output, old_rel)
                new = self._exact_managed_path(output, new_rel)
                stage = self._exact_managed_path(output, stage_rel)
                if old is not None:
                    if self.get_file_hash(old, event) != digest:
                        raise OSError('The old filename is occupied by another file; Undo will not overwrite it.')
                    if new is not None and new != old:
                        raise OSError('Both old and new filenames exist. Move the extra file aside before Undo.')
                    if stage is not None:
                        if self.get_file_hash(stage, event) != digest:
                            raise OSError('The recovery copy changed; Undo will not remove it.')
                        _retry_io(lambda: stage.unlink(), event)
                        self._move_tracking(db, output, stage, old, digest)
                else:
                    if stage is None:
                        if new is None or self.get_file_hash(new, event) != digest:
                            raise OSError('The renamed copy is missing or changed. Restore it before Undo.')
                        # The same two-phase path handles case-only Undo on Windows.
                        stage = self._rename_entry(db, output, new, output / stage_rel, digest, run_id, event)
                    elif self.get_file_hash(stage, event) != digest:
                        raise OSError('The rename recovery copy changed; Undo will not replace it.')
                    if new is not None and new.exists():
                        # A crash after the final move should not leave a second
                        # copy; preserve ambiguity rather than deleting a user file.
                        raise OSError('A second renamed copy exists. Move it aside before Undo.')
                    self._rename_entry(db, output, stage, output / old_rel, digest, run_id, event)
                db.execute('UPDATE rename_moves SET state=? WHERE run_id=? AND ordinal=?', ('restored', run_id, ordinal))
                db.commit()
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                errors.append(dict(path=new_rel, error=str(exc)))
        try:
            (Path(output) / '.smartsort_rename' / run_id).rmdir()
        except OSError:
            pass
        return dict(errors=errors)

    def _relocate_management_metadata(self, db, output, old_rel, new_rel, digest):
        db.execute('UPDATE album_covers SET relative_path=? WHERE output_root=? AND relative_path=? AND file_hash=?',
                   (new_rel, self._output_key(output), old_rel, digest))
        self._album_cover_cache = {}

    def _album_members(self, output):
        result = {}
        all_paths = []
        for category in self.get_output_categories(output):
            if category != 'Others':
                paths = self.get_category_images(output, category)
                if paths:
                    result['category:' + category] = paths
                    all_paths.extend(paths)
        for group, paths in self.get_discovered_clusters(output).items():
            result['group:' + group] = paths
            all_paths.extend(paths)
        for member, paths in self.get_family_albums(output).items():
            if paths:
                result['person:' + member] = paths
        if all_paths:
            result['all'] = list(dict.fromkeys(all_paths))
        return result

    def get_album_covers(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        albums = self._album_members(output)
        result = {}
        with self._connect() as db:
            chosen = {r[0]: (r[1], r[2]) for r in db.execute(
                'SELECT album_key,relative_path,file_hash FROM album_covers WHERE output_root=?',
                (self._output_key(output),))}
            hashes = {r[0]: r[1] for r in db.execute('SELECT relative_path,file_hash FROM output_files WHERE output_root=?',
                                                  (self._output_key(output),))}
            vectors = {}
            used_identities = set()
            cache = getattr(self, '_album_cover_cache', {})
            for key, paths in albums.items():
                path_set = set(paths)
                manual = chosen.get(key)
                if manual:
                    candidate = self._safe_tracked_path(output, manual[0])
                    if candidate is not None and str(candidate) in path_set and hashes.get(manual[0]) == manual[1]:
                        result[key] = dict(path=str(candidate), manual=True, count=len(paths))
                        continue
                ordered = sorted(paths, key=lambda p: (Path(p).name.casefold(), p))
                signature = tuple((p, hashes.get(Path(p).relative_to(output).as_posix())) for p in ordered)
                identity = (self._output_key(output), key, self.model_key, signature)
                used_identities.add(identity)
                cover = cache.get(identity)
                if cover not in path_set:
                    candidates = []
                    for path in ordered:
                        digest = hashes.get(Path(path).relative_to(output).as_posix())
                        if not digest:
                            continue
                        if digest not in vectors:
                            vectors[digest] = self._cached_embedding(db, digest)
                        if vectors[digest] is not None:
                            candidates.append((path, vectors[digest]))
                    cover = ordered[0]
                    if candidates:
                        matrix = np.asarray([x[1] for x in candidates], dtype=np.float32)
                        centre = matrix.mean(axis=0)
                        if np.linalg.norm(centre) > 1e-8:
                            cover = candidates[int(np.argmax(matrix @ (centre / np.linalg.norm(centre))))][0]
                    cache[identity] = cover
                result[key] = dict(path=cover, manual=False, count=len(paths))
            # Keep only the current library's current membership signatures.
            self._album_cover_cache = {k: v for k, v in cache.items() if k in used_identities}
        return result

    def set_album_cover(self, output_folder, album_key, path_or_none):
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            albums = self._album_members(output)
            if album_key not in albums:
                raise ValueError('This album is no longer available.')
            key = self._output_key(output)
            previous = db.execute('SELECT relative_path,file_hash,updated FROM album_covers WHERE output_root=? AND album_key=?',
                                  (key, album_key)).fetchone()
            if path_or_none is None:
                if previous is None:
                    return dict(updated=False, manual=False)
                db.execute('DELETE FROM album_covers WHERE output_root=? AND album_key=?', (key, album_key))
            else:
                record = self._management_records(db, output, [path_or_none])[0]
                if record['path'] not in set(albums[album_key]):
                    raise ValueError('Choose a photo belonging to this album.')
                if previous and previous[:2] == (record['relative'], record['file_hash']):
                    return dict(updated=False, manual=True)
                db.execute('INSERT OR REPLACE INTO album_covers VALUES(?,?,?,?,?)',
                           (key, album_key, record['relative'], record['file_hash'], time.time()))
            self._record_action(db, output, 'album_cover', dict(album_key=album_key,
                                previous=list(previous) if previous else None, label='Change album cover'))
            self._album_cover_cache = {}
        return dict(updated=True, manual=path_or_none is not None)

    def _undo_v15_action(self, db, output, kind, payload, event=None):
        if kind == 'rename':
            return self._undo_rename(db, output, payload, event)
        if kind == 'album_cover':
            key = self._output_key(output)
            previous = payload.get('previous')
            if previous is None:
                db.execute('DELETE FROM album_covers WHERE output_root=? AND album_key=?', (key, payload['album_key']))
            else:
                db.execute('INSERT OR REPLACE INTO album_covers VALUES(?,?,?,?,?)',
                           (key, payload['album_key'], previous[0], previous[1], float(previous[2])))
            self._album_cover_cache = {}
            return dict(errors=[])
        raise ValueError('This action is not a photo-management action.')

    def _log_activity(self, db, output, kind, label, details=None):
        db.execute('INSERT INTO activity_events(output_root,kind,label,created,details) VALUES(?,?,?,?,?)',
                   (self._output_key(output), str(kind), str(label), time.time(), json.dumps(details or {}, allow_nan=False)))

    def recent_activity(self, output_folder, limit=100):
        limit = max(1, min(int(limit), 300))
        key = self._output_key(output_folder)
        result = []
        with self._connect() as db:
            for row in db.execute('SELECT id,kind,label,created,undone,payload FROM action_journal '
                                  'WHERE output_root=? ORDER BY id DESC LIMIT ?', (key, limit)):
                try:
                    payload = json.loads(row[5])
                    count = payload.get('count', len(payload.get('moves', payload.get('previous', {}))))
                except (ValueError, TypeError):
                    count = 0
                result.append(dict(id='action:' + str(row[0]), kind=row[1], label=row[2], created=row[3],
                                   undone=bool(row[4]), count=int(count or 0), archived=False))
            for row in db.execute('SELECT id,kind,label,created,details FROM activity_events '
                                  'WHERE output_root=? ORDER BY id DESC LIMIT ?', (key, limit)):
                try:
                    details = json.loads(row[4])
                except (ValueError, TypeError):
                    details = {}
                result.append(dict(id='event:' + str(row[0]), kind=row[1], label=row[2], created=row[3],
                                   undone=False, count=int(details.get('count', 0)), archived=bool(details.get('archived'))))
        return sorted(result, key=lambda x: (x['created'], x['id']), reverse=True)[:limit]

    @staticmethod
    def _export_directory(destination, output):
        original = Path(destination).expanduser().absolute()
        current = original
        while current != current.parent:
            if current.is_symlink():
                raise ValueError('Choose a real export folder, not a symbolic link.')
            current = current.parent
        target = original.resolve()
        if _inside(target, output):
            raise ValueError('Choose an export folder outside the organized photo library.')
        if target.exists() and not target.is_dir():
            raise ValueError('The export destination must be a folder.')
        return target

    @staticmethod
    def _export_component(value):
        import unicodedata
        value = unicodedata.normalize('NFC', str(value))
        value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', value).strip(' .') or 'Person'
        if re.fullmatch(r'(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?', value, re.IGNORECASE):
            value = '_' + value
        while len(value.encode('utf-16-le')) // 2 > 90:
            value = value[:-1]
        return value

    def _export_records(self, db, output, records, destination, event=None, progress=None):
        report = dict(exported=0, errors=[], cancelled=False, destination=str(destination))
        try:
            for index, record in enumerate(records):
                _cancelled(event)
                try:
                    source = Path(record['path'])
                    if self._fingerprint(source) != record['fingerprint']:
                        raise OSError('The selected organized photo changed before exporting.')
                    self._copy_verified(source, destination, record['file_hash'], event)
                    report['exported'] += 1
                except ScanCancelled:
                    raise
                except (OSError, ValueError) as exc:
                    report['errors'].append(dict(path=record['path'], error=str(exc)))
                if progress:
                    progress(index + 1, len(records), 'Exporting photo copies')
        except ScanCancelled:
            report['cancelled'] = True
        return report

    def export_photos(self, output_folder, paths, destination, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        target = self._export_directory(destination, output)
        with self._exclusive(), self._connect() as db:
            records = self._management_records(db, output, paths, cancel_event)
            report = self._export_records(db, output, records, target, cancel_event, progress_callback)
            self._log_activity(db, output, 'export', f'Exported {report["exported"]} photo(s)',
                               dict(count=report['exported'], destination=str(target), cancelled=report['cancelled']))
        return report

    def export_people_albums(self, output_folder, member_ids, destination, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        target = self._export_directory(destination, output)
        ids = list(dict.fromkeys(str(v) for v in member_ids))
        report = dict(exported=0, albums=0, duplicate_copies_omitted=0, errors=[], cancelled=False,
                      destination=str(target))
        with self._exclusive(), self._connect() as db:
            members = {m['id']: m['name'] for m in self.family_members()}
            if not ids or not set(ids).issubset(members):
                raise ValueError('Choose one or more current family members.')
            albums = self.get_family_albums(output)
            jobs, used = [], set()
            for member in ids:
                paths = albums.get(member, [])
                if not paths:
                    continue
                records = self._management_records(db, output, paths, cancel_event)
                # Preserve each visible kept copy, including an earlier Keep both
                # decision. Selection deduplicates paths, never distinct photo files.
                name = self._export_component(members[member])
                if self._name_key(name) in used:
                    name += '_' + member[:8]
                used.add(self._name_key(name))
                directory = target / name
                if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                    raise ValueError(f'The export album destination is unavailable: {name}')
                jobs.append((directory, records))
            total = sum(len(records) for _, records in jobs)
            done = 0
            for directory, records in jobs:
                local_progress = None
                if progress_callback:
                    base = done
                    local_progress = lambda n, _t, message, base=base: progress_callback(base + n, total, message)
                item = self._export_records(db, output, records, directory, cancel_event, local_progress)
                done += len(records)
                report['exported'] += item['exported']
                report['albums'] += bool(item['exported'])
                report['errors'].extend(item['errors'])
                if item['cancelled']:
                    report['cancelled'] = True
                    break
            self._log_activity(db, output, 'export', f'Exported {report["exported"]} photos into {report["albums"]} people album(s)',
                               dict(count=report['exported'], albums=report['albums'], destination=str(target)))
        return report

    @staticmethod
    @contextmanager
    def _snapshot_database(path):
        # sqlite3.Connection's own context manager commits but does not close.
        # Explicit closing is essential before removing staging files on Windows.
        connection = sqlite3.connect(str(path), timeout=15)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _backup_counts(db, categories):
        counts = {'categories': len(categories)}
        for key, table in [('photos_indexed', 'output_files'), ('people', 'family_members'),
                           ('face_references', 'family_references'), ('learned_examples', 'category_examples')]:
            counts[key] = int(db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0])
        counts['favorites'] = int(db.execute('SELECT COUNT(*) FROM library_flags WHERE favorite<>0').fetchone()[0])
        return counts

    @staticmethod
    def _backup_json(data):
        return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')

    def _create_library_backup_unlocked(self, destination, cancel_event=None):
        import zipfile
        destination = Path(destination).expanduser().absolute()
        if destination.suffix.lower() != '.zip':
            destination = destination.with_name(destination.name + '.zip')
        if destination.is_symlink() or any(p.is_symlink() for p in destination.parents):
            raise ValueError('Choose a real backup location, not a symbolic link.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        _cancelled(cancel_event)
        with tempfile.TemporaryDirectory(prefix='.smartsort-backup-', dir=str(self.data_dir)) as temporary:
            stage = Path(temporary)
            snapshot = stage / 'embeddings.db'
            with self._connect() as source, self._snapshot_database(snapshot) as target:
                source.backup(target, pages=128, progress=lambda *_: _cancelled(cancel_event))
                counts = self._backup_counts(target, self.categories)
            data = {'categories.json': self._backup_json(self.categories),
                    'preferences.json': self._backup_json(self.get_preferences())}
            for name, payload in data.items():
                (stage / name).write_bytes(payload)
            names = ['embeddings.db', 'categories.json', 'preferences.json']
            manifest = dict(format='smartsort-library-backup', version=1, app_version=VERSION,
                            created=time.time(), counts=counts, contains_photos=False, contains_models=False,
                            includes_face_reference_data=True, files={})
            for name in names:
                item = stage / name
                manifest['files'][name] = dict(bytes=item.stat().st_size, sha256=self.get_file_hash(item, cancel_event))
            if sum(row['bytes'] for row in manifest['files'].values()) > 512 * 1024 * 1024:
                raise ValueError('This metadata library is larger than the 512 MB backup limit.')
            archive = stage / 'snapshot.zip'
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as package:
                package.writestr('manifest.json', self._backup_json(manifest))
                for name in names:
                    _cancelled(cancel_event)
                    package.write(stage / name, name)
            # The verified-copy helper claims a fresh name; an existing backup is never replaced.
            archive_hash = self.get_file_hash(archive, cancel_event)
            saved = self._copy_verified(archive, destination.parent, archive_hash, cancel_event,
                                        filename=destination.name)
            return dict(path=str(saved), bytes=saved.stat().st_size, created=manifest['created'],
                        counts=counts, contains_photos=False, contains_models=False,
                        includes_face_reference_data=True)

    def create_library_backup(self, destination, cancel_event=None):
        """Save SQLite metadata, categories and preferences; no full photos or models."""
        with self._exclusive():
            report = self._create_library_backup_unlocked(destination, cancel_event)
            with self._connect() as db:
                self._log_activity(db, self.default_output(), 'backup', 'Saved library metadata backup',
                                   dict(path=report['path'], count=report['counts']['photos_indexed']))
            return report

    def _validate_backup_database(self, path):
        with path.open('rb') as header:
            if header.read(16) != b'SQLite format 3\x00':
                raise ValueError('The backup database is not a SQLite file.')
        with self._connect() as current:
            expected = {row[0]: current.execute('PRAGMA table_info("' + row[0] + '")').fetchall()
                        for row in current.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()}
        conn = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            conn.execute('PRAGMA trusted_schema=OFF')
            conn.execute('PRAGMA query_only=ON')
            objects = conn.execute('SELECT type,name,sql FROM sqlite_master').fetchall()
            if any(kind in ('trigger', 'view') or (sql and 'VIRTUAL TABLE' in sql.upper())
                   for kind, _, sql in objects):
                raise ValueError('This backup contains unsupported database objects.')
            actual = {name for kind, name, _ in objects if kind == 'table' and not name.startswith('sqlite_')}
            if actual != set(expected):
                raise ValueError('This backup uses a different library schema. Restore it with its matching SmartSort version.')
            for name in actual:
                if conn.execute('PRAGMA table_info("' + name + '")').fetchall() != expected[name]:
                    raise ValueError('The backup has an incompatible database table: ' + name)
            if conn.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                raise ValueError('The backup database failed its integrity check.')
        except sqlite3.DatabaseError as exc:
            raise ValueError('The backup database is damaged or unsupported.') from exc
        finally:
            conn.close()

    @contextmanager
    def _open_library_backup(self, source, cancel_event=None):
        import zipfile
        source = Path(source).expanduser().absolute()
        if source.is_symlink() or not source.is_file():
            raise ValueError('Select an existing library backup file.')
        if source.stat().st_size > 520 * 1024 * 1024:
            raise ValueError('This backup archive is too large.')
        required = {'manifest.json', 'embeddings.db', 'categories.json', 'preferences.json'}
        with tempfile.TemporaryDirectory(prefix='.smartsort-restore-check-', dir=str(self.data_dir)) as temporary:
            stage = Path(temporary)
            try:
                with zipfile.ZipFile(source) as package:
                    entries = package.infolist()
                    if len(entries) != len(required) or {row.filename for row in entries} != required:
                        raise ValueError('The archive is not a complete SmartSort metadata backup.')
                    if sum(row.file_size for row in entries) > 512 * 1024 * 1024:
                        raise ValueError('The expanded backup is too large.')
                    for row in entries:
                        mode = row.external_attr >> 16
                        if (row.flag_bits & 1 or stat.S_ISLNK(mode) or row.is_dir()
                                or (row.filename.endswith('.json') and row.file_size > 2 * 1024 * 1024)):
                            raise ValueError('The backup contains an unsupported archive entry.')
                        # Read only four fixed filenames; never extract archive-controlled paths.
                        with package.open(row) as incoming, (stage / row.filename).open('xb') as outgoing:
                            copied = 0
                            while True:
                                _cancelled(cancel_event)
                                block = incoming.read(1024 * 1024)
                                if not block:
                                    break
                                copied += len(block)
                                if copied > row.file_size:
                                    raise ValueError('A backup member is larger than its declared size.')
                                outgoing.write(block)
                    manifest = json.loads((stage / 'manifest.json').read_text(encoding='utf-8'))
                    if (not isinstance(manifest, dict) or manifest.get('format') != 'smartsort-library-backup'
                            or manifest.get('version') != 1 or set(manifest.get('files', {})) != required - {'manifest.json'}):
                        raise ValueError('The backup manifest is unsupported or incomplete.')
                    for name, expected in manifest['files'].items():
                        item = stage / name
                        if (not isinstance(expected, dict) or expected.get('bytes') != item.stat().st_size
                                or expected.get('sha256') != self.get_file_hash(item, cancel_event)):
                            raise ValueError('A backup member failed its checksum: ' + name)
                categories = json.loads((stage / 'categories.json').read_text(encoding='utf-8'))
                preferences = json.loads((stage / 'preferences.json').read_text(encoding='utf-8'))
                if not isinstance(categories, dict) or any(not isinstance(k, str) or sanitize_name(k) != k
                                                          or not isinstance(v, str) for k, v in categories.items()):
                    raise ValueError('The category definitions in the backup are invalid.')
                if not isinstance(preferences, dict) or len(self._backup_json(preferences)) > 1048576:
                    raise ValueError('The preferences in the backup are invalid.')
                self._validate_backup_database(stage / 'embeddings.db')
                with self._snapshot_database(stage / 'embeddings.db') as db:
                    counts = self._backup_counts(db, categories)
                created = float(manifest.get('created', 0))
                if not np.isfinite(created):
                    raise ValueError('The backup creation date is invalid.')
                yield stage, dict(created=created, counts=counts, version=str(manifest.get('app_version', '')),
                                  contains_photos=False, contains_models=False, includes_face_reference_data=True,
                                  categories=categories, preferences=preferences)
            except (zipfile.BadZipFile, KeyError, TypeError, UnicodeError, sqlite3.DatabaseError) as exc:
                raise ValueError('The selected backup is damaged or not a supported SmartSort backup.') from exc

    def inspect_library_backup(self, source, cancel_event=None):
        path = Path(source).expanduser().absolute()
        before = self._fingerprint(path)
        digest = self.get_file_hash(path, cancel_event)
        with self._open_library_backup(path, cancel_event) as (_, details):
            summary = {k: v for k, v in details.items() if k not in ('categories', 'preferences')}
        if self._fingerprint(path) != before:
            raise OSError('The backup changed during inspection. Select it again.')
        now = time.monotonic()
        previews = {key: value for key, value in getattr(self, '_restore_previews', {}).items()
                    if now - value['created'] <= 600}
        while len(previews) >= 4:
            previews.pop(next(iter(previews)))
        token = uuid.uuid4().hex
        previews[token] = dict(path=str(path), fingerprint=before, digest=digest, created=now)
        self._restore_previews = previews
        return dict(token=token, name=path.name, **summary)

    def _preserve_restore_file_tracking(self, restored, current, output, cancel_event=None):
        """Metadata restore cannot turn back filesystem operations performed since backup."""
        tracking = ('outputs', 'output_files', 'input_occurrences', 'near_groups', 'near_quarantine')
        for table in tracking:
            rows = current.execute('SELECT * FROM ' + table).fetchall()
            roots = sorted({row[0] for row in rows})
            if roots:
                restored.executemany('DELETE FROM ' + table + ' WHERE output_root=?', [(r,) for r in roots])
            if rows:
                placeholders = ','.join('?' for _ in rows[0])
                restored.executemany('INSERT OR REPLACE INTO ' + table + ' VALUES(' + placeholders + ')', rows)
        root_key = self._output_key(output)
        paths = self._album_members(output).get('all', []) if Path(output).is_dir() else []
        if len(paths) > MAX_SCAN_IMAGES:
            raise ValueError(f'The selected library contains more than {MAX_SCAN_IMAGES:,} photos. Restore a smaller library.')
        actual, hashes = {}, {}
        for value in paths:
            _cancelled(cancel_event)
            path = Path(value)
            relative = path.relative_to(output).as_posix()
            if self._safe_tracked_path(output, relative) is None:
                continue
            before = self._fingerprint(path)
            digest = self.get_file_hash(path, cancel_event)
            if self._fingerprint(path) != before:
                raise OSError('A library photo changed during restore preparation. Try again after it finishes copying.')
            actual[relative] = digest
            hashes.setdefault(digest, []).append(relative)
        # Retain valid recovery copies, then rebuild the visible file index from reality.
        for relative, digest in restored.execute('SELECT relative_path,file_hash FROM output_files WHERE output_root=?',
                                                  (root_key,)).fetchall():
            if self._visible_relative(relative) or self._safe_tracked_path(output, relative) is None:
                restored.execute('DELETE FROM output_files WHERE output_root=? AND relative_path=?', (root_key, relative))
        restored.executemany('INSERT OR REPLACE INTO output_files VALUES(?,?,?)',
                             [(root_key, relative, digest) for relative, digest in actual.items()])
        for digest, relative in restored.execute('SELECT file_hash,relative_path FROM outputs WHERE output_root=?',
                                                 (root_key,)).fetchall():
            if actual.get(relative) != digest:
                restored.execute('DELETE FROM outputs WHERE output_root=? AND file_hash=?', (root_key, digest))
        for digest, relatives in hashes.items():
            restored.execute('INSERT OR IGNORE INTO outputs VALUES(?,?,?)', (root_key, digest, sorted(relatives)[0]))
        for source_key, digest, relative in restored.execute('SELECT source_key,file_hash,relative_path FROM input_occurrences '
                                                            'WHERE output_root=?', (root_key,)).fetchall():
            if relative and actual.get(relative) != digest:
                replacement = sorted(hashes[digest])[0] if digest in hashes else None
                restored.execute('UPDATE input_occurrences SET relative_path=? WHERE output_root=? AND source_key=?',
                                 (replacement, root_key, source_key))
        for album_key, relative, digest in restored.execute('SELECT album_key,relative_path,file_hash FROM album_covers '
                                                            'WHERE output_root=?', (root_key,)).fetchall():
            if actual.get(relative) != digest and digest in hashes:
                restored.execute('UPDATE album_covers SET relative_path=? WHERE output_root=? AND album_key=?',
                                 (sorted(hashes[digest])[0], root_key, album_key))

    def restore_library_backup(self, token, cancel_event=None):
        plan = getattr(self, '_restore_previews', {}).get(str(token))
        if plan is None or time.monotonic() - plan['created'] > 600:
            raise ValueError('This restore preview expired. Select the backup again.')
        path = Path(plan['path'])
        with self._exclusive():
            _cancelled(cancel_event)
            if self._fingerprint(path) != plan['fingerprint'] or self.get_file_hash(path, cancel_event) != plan['digest']:
                raise ValueError('The backup changed after its preview. Select it again.')
            output = Path(self.default_output()).expanduser().resolve()
            self._check_runtime_restore_ready()
            with self._connect() as current:
                for root, relative in current.execute('SELECT output_root,stage_relative FROM rename_moves'):
                    if self._safe_tracked_path(root, relative) is not None:
                        raise ValueError('Finish Undo for the interrupted photo rename before restoring metadata.')
            with self._open_library_backup(path, cancel_event) as (stage, details):
                current_snapshot = stage / 'before.db'
                with self._connect() as current, self._snapshot_database(current_snapshot) as saved:
                    current.backup(saved, pages=128, progress=lambda *_: _cancelled(cancel_event))
                with self._snapshot_database(stage / 'embeddings.db') as restored, self._snapshot_database(current_snapshot) as saved:
                    self._preserve_restore_file_tracking(restored, saved, output, cancel_event)
                    # Photos were not restored; old Undo could target the wrong physical state.
                    for root, kind, label, created in restored.execute('SELECT output_root,kind,label,created FROM action_journal').fetchall():
                        restored.execute('INSERT INTO activity_events(output_root,kind,label,created,details) VALUES(?,?,?,?,?)',
                                         (root, kind, label, created, json.dumps(dict(archived=True))))
                    restored.execute('DELETE FROM action_journal')
                    restored.execute('DELETE FROM rename_moves')
                    self._archive_runtime_actions(restored)
                    restored.commit()
                preferences = dict(details['preferences'])
                preferences['output_folder'] = str(output)
                preferences['strict_offline'] = self.strict_offline
                (stage / 'preferences.json').write_bytes(self._backup_json(preferences))
                # A full, separately kept metadata snapshot is ready before touching live metadata.
                backup_name = 'SmartSort_before_restore_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8] + '.zip'
                safety = self._create_library_backup_unlocked(self.data_dir / 'backups' / backup_name, cancel_event)
                _cancelled(cancel_event)
                original_json = {self.categories_path: self.categories_path.read_bytes() if self.categories_path.exists() else None,
                                 self.preferences_path: self.preferences_path.read_bytes() if self.preferences_path.exists() else None}
                original_categories = dict(self.categories)
                # DB restoration uses SQLite backup, including an existing journal safely.
                # Cancellation stops before this short commit section; never leave half a metadata restore.
                try:
                    with self._snapshot_database(stage / 'embeddings.db') as source, self._connect() as live:
                        source.backup(live)
                    _atomic_json(self.categories_path, details['categories'])
                    self._replace_preferences(preferences)
                    self.categories = dict(details['categories'])
                    self._initialize_database()
                except Exception as exc:
                    rollback_errors = []
                    try:
                        with self._snapshot_database(current_snapshot) as source, self._connect() as live:
                            source.backup(live)
                    except Exception as failure:
                        rollback_errors.append(str(failure))
                    for destination, payload in original_json.items():
                        try:
                            if payload is None:
                                destination.unlink(missing_ok=True)
                            else:
                                # Fixed app metadata destinations only; no photo paths.
                                temporary = destination.with_name('.' + destination.name + '.restore-rollback-' + uuid.uuid4().hex)
                                temporary.write_bytes(payload)
                                try:
                                    _retry_io(lambda: os.replace(temporary, destination))
                                finally:
                                    temporary.unlink(missing_ok=True)
                        except Exception as failure:
                            rollback_errors.append(str(failure))
                    self.categories = original_categories
                    message = 'Metadata restore failed; the prior metadata was restored.'
                    if rollback_errors:
                        message = 'Metadata restore failed and automatic rollback was incomplete: ' + '; '.join(rollback_errors)
                    raise RuntimeError(message + ' Safety backup: ' + safety['path']) from exc
                self._text_cache = None
                self._concept_cache = None
                self._learned_vectors_cache = None
                self._album_cover_cache = {}
                self._rename_previews = {}
                self._restore_previews = {}
                hook = getattr(self, '_after_metadata_restore', None)
                if hook is not None:
                    hook()
                with self._connect() as db:
                    self._log_activity(db, output, 'restore', 'Restored library metadata; kept current photo files',
                                       dict(backup_path=safety['path'], count=details['counts']['photos_indexed']))
                return dict(restored=True, backup_path=safety['path'], photos_unchanged=True,
                            warnings=['The current photo destination and file locations were preserved.',
                                      'Previous Undo history was retired because photos are not part of a metadata backup.'])

# END V1_5 PHOTO MANAGEMENT



# BEGIN V1_5_1 FEATURES
class OfflineFeatures:
    """Portable runtime paths, verified local AI resources, and safe library rebinding."""

    MODEL_SPECS = {'clip': {'repo': 'laion/CLIP-ViT-B-32-laion2B-s34B-b79K', 'revision': '1a25a446712ba5ee05982a381eed697ef9b435cf', 'files': [{'name': 'open_clip_config.json', 'size': 604, 'sha256': '4302a891b495ad0966d1e7eeff102b5f34a3f1e647e57a9198933f862d5f8ba7'}, {'name': 'open_clip_model.safetensors', 'size': 605143316, 'sha256': 'ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6'}, {'name': 'open_clip_pytorch_model.bin', 'size': 605219813, 'sha256': '1bd3c7172de5b207ceac554f5ab5266166f3b9baccc9af5989bc801016d080ad'}]}, 'florence': {'repo': 'florence-community/Florence-2-base-ft', 'revision': '0b03b6f15a4a211370fb204aee4e7dd48887ea37', 'files': [{'name': 'added_tokens.json', 'size': 22430, 'sha256': '1d75deda84dfa81fb6c09301f3fed00f9695059568bbb1403a6bf299cd84fc37'}, {'name': 'config.json', 'size': 2387, 'sha256': '2a4dfe9885d183da121f239ada734bd700ee6908b650a7a25ab32eb104fe1d7a'}, {'name': 'generation_config.json', 'size': 292, 'sha256': '0251459c49cc358ac033b5d4b8569e61ac22bde5d76be404b97a44cfb33fb12e'}, {'name': 'merges.txt', 'size': 456318, 'sha256': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}, {'name': 'model.safetensors', 'size': 463178864, 'sha256': 'ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42'}, {'name': 'preprocessor_config.json', 'size': 603, 'sha256': '1396ec5a0a7adfe1c04fb777b09e8ba753be6dbb5868212ab3c3ef39d91fe031'}, {'name': 'processor_config.json', 'size': 2264, 'sha256': 'cd0e3bf41a39b1276503fbd273bc03b9afc70d7a15ea681a92a1b4b77f858ee6'}, {'name': 'special_tokens_map.json', 'size': 146627, 'sha256': '72ff172dc769bc1551b1b4211628ce3271643bc60379e4da45d85a9be9332c39'}, {'name': 'tokenizer.json', 'size': 3748144, 'sha256': '3ad7001f773409abe6bba33eac92662611a73d72f459bda2f00d2a221dd31ce4'}, {'name': 'tokenizer_config.json', 'size': 197922, 'sha256': 'cb5f80bd9afa767bb1bb798ee5f0a79eae45239b8e72506166b4218175a16723'}, {'name': 'vocab.json', 'size': 798293, 'sha256': 'ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e'}]}}

    BPE_SPEC = {'name': 'bpe_simple_vocab_16e6.txt.gz', 'size': 1356917,
                'sha256': '924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'}

    @staticmethod
    @contextmanager
    def _runtime_sqlite(path, readonly=False):
        target = Path(path).resolve()
        db = sqlite3.connect(target.as_uri() + '?mode=ro' if readonly else str(target),
                             uri=readonly, timeout=15)
        try:
            db.execute('PRAGMA busy_timeout=15000')
            if readonly:
                db.execute('PRAGMA query_only=ON')
                db.execute('PRAGMA trusted_schema=OFF')
            yield db
            if not readonly:
                db.commit()
        except Exception:
            if not readonly:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def default_data_directory():
        override = os.environ.get('SMARTSORT_DATA_DIR')
        if override:
            value = Path(override).expanduser()
            if not value.is_absolute():
                raise ValueError('SMARTSORT_DATA_DIR must be an absolute directory.')
            return value.resolve()
        return (local_data_root() / APP_NAME).resolve()

    def _resolve_app_path(self, value):
        """settings.json paths may be relative to the app folder and may use %VARIABLES%."""
        if not isinstance(value, str) or not value.strip():
            return None
        candidate = Path(os.path.expandvars(value.strip())).expanduser()
        if not candidate.is_absolute():
            candidate = self.app_dir / candidate
        return candidate.resolve()

    def _setup_runtime(self, data_dir=None, resource_dir=None, offline=None, settings_path=None):
        self.is_packaged = bool(getattr(sys, 'frozen', False))
        self.app_dir = app_directory()
        self.resource_dir = Path(resource_dir).resolve() if resource_dir else resource_directory()
        self._runtime_notices = []
        self._asset_hash_cache = {}
        self._relocation_previews = {}
        self._legacy_previews = {}
        self._settings_lock = threading.RLock()
        # One settings file next to the app, so it travels with the program folder.
        explicit = settings_path or os.environ.get('PIC_SORT_SETTINGS')
        if explicit:
            self.settings_path = Path(explicit).expanduser().resolve()
        elif (self.app_dir / SETTINGS_FILE).is_file() or _writable_directory(self.app_dir):
            self.settings_path = self.app_dir / SETTINGS_FILE
        else:
            self.settings_path = local_data_root() / APP_NAME / SETTINGS_FILE
            self._runtime_notices.append(f'The app folder is read-only, so settings are kept in {self.settings_path}.')
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings = self._read_settings_file()
        configured_data = self._resolve_app_path(settings.get('data_folder'))
        if data_dir is not None:
            self.data_dir = Path(data_dir).expanduser().resolve()
        elif os.environ.get('SMARTSORT_DATA_DIR') or configured_data is None:
            self.data_dir = self.default_data_directory()
        else:
            self.data_dir = configured_data
            if not _writable_directory(self.data_dir):
                fallback = self.default_data_directory()
                self._runtime_notices.append(f'The data folder in settings.json ({self.data_dir}) is not writable; using {fallback}.')
                self.data_dir = fallback
        self.data_dir.parent.mkdir(parents=True, exist_ok=True)
        if data_dir is None and not self.is_packaged and self.app_dir != self.data_dir:
            legacy_exists = (self.app_dir / 'embeddings.db').is_file() or (self.app_dir / CATEGORIES_FILE).is_file()
            empty = not self.data_dir.exists() or (self.data_dir.is_dir() and not any(self.data_dir.iterdir()))
            if legacy_exists and empty:
                stage = Path(tempfile.mkdtemp(prefix='.smartsort-migrate-', dir=str(self.data_dir.parent)))
                try:
                    self._stage_legacy_files(self.app_dir, stage)
                    _atomic_json(stage / 'migration_v1_5_1.json', dict(source=str(self.app_dir), created=time.time(), version=VERSION))
                    if self.data_dir.exists():
                        self.data_dir.rmdir()
                    os.replace(stage, self.data_dir)
                    self._runtime_notices.append(f'Existing application data was copied to your writable {APP_NAME} data folder. The old files were preserved.')
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.NamedTemporaryFile(prefix='.write-check-', dir=str(self.data_dir)) as probe:
                probe.write(b'SmartSort storage check')
                probe.flush()
        except OSError as exc:
            raise OSError(f'{APP_NAME} cannot write application data in {self.data_dir}. '
                          f'Set "data_folder" in {self.settings_path} to a writable folder. {exc}') from exc
        settings = self._migrate_preferences_file(settings)
        default_offline = settings.get('strict_offline', True)
        self.strict_offline = bool(default_offline if offline is None else offline)
        # Downloads go to <app>/models (portable), or "models_folder" in settings.json.
        self.models_dir = self._resolve_app_path(settings.get('models_folder')) or (self.app_dir / 'models')
        if not _writable_directory(self.models_dir.parent):
            self.models_dir = self.data_dir / 'model_assets'

    def _model_roots(self):
        """Folders searched for model weights, in order. Only models_dir is ever written."""
        roots = [self.resource_dir / 'models', self.app_dir / 'models', self.models_dir,
                 self.data_dir / 'model_assets', self.data_dir / 'models']
        extra = self._settings_data().get('extra_model_folders', [])
        if isinstance(extra, list):
            roots.extend(p for p in (self._resolve_app_path(v) for v in extra[:8]) if p is not None)
        # Reuse weights an earlier SmartSort 1.5.x already prepared on this computer (read only).
        roots.append(local_data_root() / 'SmartSort' / 'model_assets')
        return list(dict.fromkeys(p.resolve() for p in roots))

    def _asset_valid(self, path, spec, verify=False, event=None):
        try:
            path = Path(path)
            if not path.is_file() or path.is_symlink():
                return False, 'missing'
            stamp = self._fingerprint(path)
            if path.stat().st_size != spec['size']:
                return False, 'wrong size'
            key = (str(path), stamp, spec['sha256'])
            if self._asset_hash_cache.get(key):
                return True, 'verified'
            if verify:
                if self.get_file_hash(path, event) != spec['sha256'] or self._fingerprint(path) != stamp:
                    return False, 'checksum mismatch'
                self._asset_hash_cache[key] = True
                # Keep only bounded verification entries; old fingerprints expire.
                if len(self._asset_hash_cache) > 128:
                    self._asset_hash_cache = {key: True}
                return True, 'verified'
            return True, 'present'
        except (OSError, ValueError) as exc:
            return False, str(exc)

    def _component_specs(self, key):
        if key == 'openclip':
            rows = self.MODEL_SPECS['clip']['files']
            common = [row for row in rows if row['name'] == 'open_clip_config.json'] + [self.BPE_SPEC]
            return 'openclip', common, [row for row in rows if row['name'].endswith(('.safetensors', '.bin'))]
        if key == 'florence':
            return 'florence2', self.MODEL_SPECS['florence']['files'], []
        name = 'face_detection_yunet_2023mar.onnx' if key == 'yunet' else 'face_recognition_sface_2021dec.onnx'
        return 'faces', [dict(name=name, size=FACE_MODELS[name]['size'], sha256=FACE_MODELS[name]['sha256'])], []

    def _local_component(self, key, verify=False, event=None):
        folder, required, alternatives = self._component_specs(key)
        problems = []
        for root in self._model_roots():
            directories = [root / folder]
            if folder == 'faces':
                directories.append(root)  # V1.5 face models are flat and remain reusable.
            for directory in directories:
                if not directory.is_dir() or directory.is_symlink():
                    continue
                chosen = list(required)
                if alternatives:
                    match = None
                    for spec in alternatives:
                        valid, _ = self._asset_valid(directory / spec['name'], spec, verify, event)
                        if valid:
                            match = spec
                            break
                    if match is None:
                        problems.append(f'{directory.name}: checkpoint missing or invalid')
                        continue
                    chosen.append(match)
                states = [self._asset_valid(directory / spec['name'], spec, verify, event) for spec in chosen]
                if all(valid for valid, _ in states):
                    return dict(path=directory, files=chosen,
                                verified=all(state == 'verified' for _, state in states),
                                checkpoint=directory / match['name'] if alternatives else None)
                problems.append(f'{directory.name}: one or more resources are missing or invalid')
        return dict(path=None, files=[], verified=False, checkpoint=None, error='; '.join(problems[:2]) or 'Local model files have not been prepared.')

    def _component_download_bytes(self, key):
        folder, required, alternatives = self._component_specs(key)
        weights = [row for row in alternatives if row['name'].endswith('.safetensors')]
        return sum(spec['size'] for spec in required + weights if spec['name'] != self.BPE_SPEC['name'])

    def runtime_status(self, verify=False, cancel_event=None, progress_callback=None):
        keys = [('openclip', 'OpenCLIP image and text model'), ('florence', 'Florence-2 descriptions'),
                ('yunet', 'YuNet face detector'), ('sface', 'SFace recognition')]
        rows = []
        for index, (key, name) in enumerate(keys):
            _cancelled(cancel_event)
            found = self._local_component(key, bool(verify), cancel_event)
            rows.append(dict(key=key, name=name, state='ready' if found['verified'] else 'present' if found['path'] else 'missing',
                             ready=found['verified'], path=str(found['path'] or ''), error=found.get('error', ''),
                             required=key != 'florence', download_mb=round(self._component_download_bytes(key) / 1048576)))
            if progress_callback:
                progress_callback(index + 1, len(keys), 'Verifying local model resources')
        packages = {}
        for name in ['torch', 'torchvision', 'open_clip_torch', 'transformers', 'opencv-python', 'opencv-python-headless', 'Pillow', 'pillow-heif', 'pywebview']:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = ''
        installed = bool(packages['torch'] and packages['torchvision'] and packages['open_clip_torch'] and packages['transformers']
                         and (packages['opencv-python'] or packages['opencv-python-headless']))
        missing = [row for row in rows if row['state'] == 'missing']
        return dict(strict_offline=self.strict_offline, packaged=self.is_packaged, app_name=APP_NAME, version=VERSION,
                    app_dir=str(self.app_dir), resource_dir=str(self.resource_dir), data_dir=str(self.data_dir),
                    settings_path=str(self.settings_path), models_dir=str(self.models_dir), models=rows, packages=packages,
                    model_roots=[str(p) for p in self._model_roots()],
                    offline_models_ready=all(row['ready'] for row in rows),
                    models_present=not any(row['required'] for row in missing),
                    missing_models=[row['name'] for row in missing],
                    download_mb=sum(row['download_mb'] for row in missing),
                    storage_writable=os.access(self.data_dir, os.W_OK), runtime_packages_present=installed,
                    python=sys.version.split()[0], warnings=[])

    def set_offline_mode(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('Offline mode must be true or false.')
        with self._exclusive():
            self.set_preferences({'strict_offline': enabled})
            self.strict_offline = enabled
        return self.runtime_status()

    def _missing_model(self, name):
        return RuntimeError(f'{name} model files are missing. Open Settings → AI models and choose Download, '
                            f'or copy a prepared "models" folder next to the app (see BUILD.md).')

    def load_model(self, device=None):
        requested = device or self.device_preference
        if requested not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Device must be auto, cpu or cuda.')
        self.device_preference = requested
        if self.model is not None:
            # The original method handles device switches; it cannot download when
            # self.model is already loaded.
            return self._legacy_load_model(requested)
        found = self._local_component('openclip', verify=True)
        if found['path'] is None:
            if self.strict_offline:
                raise self._missing_model('OpenCLIP')
            return self._legacy_load_model(requested)
        try:
            import torch
            import open_clip
            from open_clip.tokenizer import SimpleTokenizer
        except Exception as exc:
            advice = 'Repair the SmartSort installation.' if self.is_packaged else 'Use your working environment with PyTorch, torchvision and open_clip_torch installed.'
            raise RuntimeError(f'OpenCLIP runtime could not load. {advice} {exc}') from exc
        self.torch = torch
        target = 'cuda' if requested != 'cpu' and torch.cuda.is_available() else 'cpu'
        if requested == 'cuda' and target != 'cuda':
            raise RuntimeError('CUDA is unavailable; choose Automatic or CPU.')
        if target == 'cuda':
            self._park_caption_model()
        if self.model_name != 'ViT-B-32' or self.pretrained != 'laion2b_s34b_b79k':
            raise ValueError('This verified local bundle is for ViT-B-32/laion2b_s34b_b79k.')
        # These are the original laion2b_s34b_b79k preprocessing values. A local
        # checkpoint does not cause OpenCLIP to apply the named pretrained config.
        config = json.loads((found['path'] / 'open_clip_config.json').read_text(encoding='utf-8'))
        expected = config['model_cfg']
        if open_clip.get_model_config(self.model_name) != expected:
            raise RuntimeError('OpenCLIP architecture differs from the prepared bundle. Restore the supported package version.')
        prep = config.get('preprocess_cfg', {})
        kwargs = dict(pretrained=str(found['checkpoint']), pretrained_hf=False, load_weights_only=True,
                      force_quick_gelu=False, image_mean=tuple(prep.get('mean', (.48145466, .4578275, .40821073))),
                      image_std=tuple(prep.get('std', (.26862954, .26130258, .27577711))),
                      image_interpolation=prep.get('interpolation', 'bicubic'), image_resize_mode=prep.get('resize_mode', 'shortest'))
        # open_clip renamed some arguments over time (load_weights_only -> weights_only in 3.x/4.x).
        import inspect
        accepted = inspect.signature(open_clip.create_model_and_transforms).parameters
        if 'load_weights_only' not in accepted:
            value = kwargs.pop('load_weights_only')
            if 'weights_only' in accepted:
                kwargs['weights_only'] = value
        if 'pretrained_hf' not in accepted:
            kwargs.pop('pretrained_hf')
        try:
            try:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(self.model_name, device=target, **kwargs)
            except RuntimeError as exc:
                if target != 'cuda' or requested != 'auto':
                    raise
                self._warn(f'CUDA initialization failed; using CPU. {exc}')
                target = 'cpu'
                torch.cuda.empty_cache()
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(self.model_name, device=target, **kwargs)
            self.tokenizer = SimpleTokenizer(bpe_path=str(found['path'] / self.BPE_SPEC['name']), context_length=77)
            self.model.eval()
            self.device = target
            self._embedding_dim = getattr(getattr(self.model, 'visual', None), 'output_dim', None)
            self.logger.info('Loaded verified local OpenCLIP on %s', target)
        except Exception:
            self.model = self.preprocess = self.tokenizer = None
            raise

    def _load_caption_model(self, event=None, force_cpu=False):
        _cancelled(event)
        if getattr(self, '_caption_model', None) is None:
            found = self._local_component('florence', verify=True, event=event)
            if found['path'] is None:
                if self.strict_offline:
                    raise self._missing_model('Florence-2')
                return self._legacy_load_caption_model(event, force_cpu)
            try:
                import torch
                from transformers import AutoProcessor, Florence2ForConditionalGeneration
            except Exception as exc:
                advice = 'Repair the SmartSort installation.' if self.is_packaged else 'Install transformers==4.57.3 in your working environment.'
                raise RuntimeError(f'Caption support could not load. {advice} {exc}') from exc
            self.torch = torch
            target = 'cuda' if not force_cpu and self.device_preference != 'cpu' and torch.cuda.is_available() else 'cpu'
            dtype = torch.float16 if target == 'cuda' else torch.float32
            if target == 'cuda' and self.model is not None and self.device == 'cuda':
                self.model.to('cpu')
                self.device = 'cpu'
                self._text_cache = None
                torch.cuda.empty_cache()
            processor = AutoProcessor.from_pretrained(str(found['path']), local_files_only=True,
                                                     trust_remote_code=False, use_fast=False)
            _cancelled(event)
            model = Florence2ForConditionalGeneration.from_pretrained(str(found['path']), local_files_only=True,
                    trust_remote_code=False, use_safetensors=True, dtype=dtype, attn_implementation='eager')
            self._caption_processor, self._caption_model = processor, model.eval()
            self._caption_model.to(device=target, dtype=dtype)
            self._caption_device, self._caption_dtype = target, dtype
            self._caption_error = ''
            return self._caption_model, self._caption_processor
        # Loaded models only use a device/dtype switch here, without any Hub access.
        return self._legacy_load_caption_model(event, force_cpu)

    def caption_status(self):
        found = self._local_component('florence', verify=False)
        try:
            version = importlib.metadata.version('transformers')
            available = tuple(int(x) for x in re.findall(r'\d+', version)[:2]) >= (4, 56)
        except importlib.metadata.PackageNotFoundError:
            version, available = '', False
        loaded = getattr(self, '_caption_model', None) is not None
        return dict(available=available, loaded=loaded, downloaded=loaded or found['path'] is not None,
                    model='Florence-2 Base-ft', version=version, device=getattr(self, '_caption_device', 'cpu'),
                    error=getattr(self, '_caption_error', ''), strict_offline=self.strict_offline)

    def _ensure_face_models(self, event=None):
        if self._face_recognizer is not None:
            return
        detector = self._local_component('yunet', verify=True, event=event)
        recognizer = self._local_component('sface', verify=True, event=event)
        if detector['path'] is None or recognizer['path'] is None:
            if self.strict_offline:
                raise self._missing_model('Face recognition')
            return self._legacy_ensure_face_models(event)
        try:
            import cv2
            yunet = cv2.FaceDetectorYN.create(str(detector['path'] / 'face_detection_yunet_2023mar.onnx'), '',
                    (320, 320), score_threshold=.85, nms_threshold=.3, top_k=5000)
            sface = cv2.FaceRecognizerSF.create(str(recognizer['path'] / 'face_recognition_sface_2021dec.onnx'), '')
            self._cv, self._face_detector, self._face_recognizer = cv2, yunet, sface
        except Exception as exc:
            raise RuntimeError(f'The local face-recognition runtime could not load: {exc}') from exc

    def _copy_prepared_asset(self, source, destination, spec, event=None):
        _cancelled(event)
        source = Path(source)
        if not source.is_file() or source.stat().st_size != spec['size'] or self.get_file_hash(source, event) != spec['sha256']:
            raise ValueError(f'Model resource failed its published checksum: {spec["name"]}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if self.get_file_hash(destination, event) != spec['sha256']:
            raise OSError(f'The copied model resource failed verification: {spec["name"]}')

    def _download_asset(self, url, destination, spec, event=None, progress=None, offset=0, total=0, label=''):
        """Stream one published file, enforce its size, and keep it only if its SHA-256 matches."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.part')
        request = urllib.request.Request(url, headers={'User-Agent': f'{APP_NAME}/{VERSION}'})
        digest, size = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(request, timeout=60) as incoming, temporary.open('wb') as outgoing:
                last = 0.0
                while True:
                    _cancelled(event)
                    chunk = incoming.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > spec['size']:
                        raise ValueError(f'{spec["name"]} is larger than the published file.')
                    digest.update(chunk)
                    outgoing.write(chunk)
                    if progress and time.monotonic() - last > .25:
                        last = time.monotonic()
                        progress((offset + size) // 1048576, max(1, total // 1048576),
                                 f'Downloading {label}: {spec["name"]}')
            if size != spec['size'] or digest.hexdigest() != spec['sha256']:
                raise ValueError(f'{spec["name"]} did not match its published checksum.')
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return size

    def _hf_cached_asset(self, repo, revision, spec, event=None):
        """A matching file already in the local Hugging Face cache, if any."""
        try:
            from huggingface_hub import try_to_load_from_cache
        except Exception:
            return None
        for rev in (revision, 'main'):
            try:
                cached = try_to_load_from_cache(repo, spec['name'], revision=rev)
            except Exception:
                continue
            if isinstance(cached, str) and Path(cached).is_file() and Path(cached).stat().st_size == spec['size'] \
                    and self.get_file_hash(cached, event) == spec['sha256']:
                return Path(cached)
        return None

    def prepare_offline_models(self, cancel_event=None, progress_callback=None, allow_download=False):
        """Create a complete, verified model bundle in models_dir.

        Verified files already on this computer (any model folder or the Hugging Face cache)
        are copied. Missing files are downloaded only when allow_download is true or strict
        offline mode is off. Every file is checked against its published SHA-256.
        """
        online = bool(allow_download) or not self.strict_offline
        report = dict(prepared=0, downloaded=0, models_dir=str(self.models_dir), errors=[], cancelled=False, ready=False)
        with self._exclusive():
            self.models_dir.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix='.model-assets-', dir=str(self.models_dir.parent)))
            try:
                jobs, downloads = [], []
                repos = {'openclip': self.MODEL_SPECS['clip'], 'florence': self.MODEL_SPECS['florence']}
                labels = {'openclip': 'OpenCLIP', 'florence': 'Florence-2', 'yunet': 'face detector', 'sface': 'face recognition'}
                for key in ('openclip', 'florence', 'yunet', 'sface'):
                    _cancelled(cancel_event)
                    if progress_callback:
                        progress_callback(0, 0, f'Checking {labels[key]} files')
                    local = self._local_component(key, verify=True, event=cancel_event)
                    folder, required, alternatives = self._component_specs(key)
                    if local['path'] is not None:
                        jobs.extend((local['path'] / spec['name'], stage / folder / spec['name'], spec) for spec in local['files'])
                        continue
                    specs = list(required)
                    if alternatives:
                        specs.append(next(row for row in alternatives if row['name'].endswith('.safetensors')))
                    for spec in specs:
                        destination = stage / folder / spec['name']
                        if spec['name'] == self.BPE_SPEC['name']:
                            import open_clip.tokenizer as clip_tokenizer
                            jobs.append((Path(clip_tokenizer.default_bpe()), destination, spec))
                            continue
                        repo = repos.get(key)
                        cached = self._hf_cached_asset(repo['repo'], repo['revision'], spec, cancel_event) if repo else None
                        if cached is not None:
                            jobs.append((cached, destination, spec))
                            continue
                        if not online:
                            raise self._missing_model(labels[key])
                        if repo:
                            url = (f'https://huggingface.co/{repo["repo"]}/resolve/{repo["revision"]}/'
                                   + urllib.request.quote(spec['name']))
                        else:
                            url = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
                                   + FACE_MODELS[spec['name']]['directory'] + '/' + spec['name'])
                        downloads.append((url, destination, spec, labels[key]))
                total = sum(spec['size'] for _, _, spec, _ in downloads)
                done = 0
                for url, destination, spec, label in downloads:
                    done += self._download_asset(url, destination, spec, cancel_event, progress_callback, done, total, label)
                    report['downloaded'] += 1
                manifest = dict(format='smartsort-model-bundle', version=1, created=time.time(), models={}, files={})
                for index, (source, destination, spec) in enumerate(jobs):
                    self._copy_prepared_asset(source, destination, spec, cancel_event)
                    report['prepared'] += 1
                    if progress_callback:
                        progress_callback(index + 1, len(jobs), 'Copying and verifying local model files')
                for path in stage.rglob('*'):
                    if path.is_file() and path.name != 'model_manifest.json':
                        relative = path.relative_to(stage).as_posix()
                        manifest['files'][relative] = dict(bytes=path.stat().st_size)
                manifest['models'] = {key: dict(repo=spec['repo'], revision=spec['revision']) for key, spec in self.MODEL_SPECS.items()}
                _atomic_json(stage / 'model_manifest.json', manifest)
                _cancelled(cancel_event)
                previous = None
                if self.models_dir.exists():
                    if self.models_dir.is_symlink() or not self.models_dir.is_dir():
                        raise ValueError('The model folder is not a regular folder.')
                    allowed = {'openclip', 'florence2', 'faces', 'model_manifest.json'}
                    if any(p.name not in allowed for p in self.models_dir.iterdir()):
                        raise ValueError(f'{self.models_dir} contains other files. Empty it or choose another models_folder in settings.json.')
                    previous = self.models_dir.with_name('.models-previous-' + uuid.uuid4().hex)
                    os.replace(self.models_dir, previous)
                try:
                    os.replace(stage, self.models_dir)
                except Exception:
                    if previous is not None:
                        os.replace(previous, self.models_dir)
                    raise
                if previous is not None:
                    shutil.rmtree(previous)
                self._asset_hash_cache = {}
                report['ready'] = self.runtime_status(verify=True, cancel_event=cancel_event)['offline_models_ready']
            except ScanCancelled:
                report['cancelled'] = True
            except Exception as exc:
                report['errors'].append(dict(path=str(self.models_dir), error=str(exc)))
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        return report

    def _after_metadata_restore(self):
        VisualIntelligenceFeatures._after_metadata_restore(self)
        self._text_cache = self._concept_cache = self._learned_vectors_cache = None
        self._album_cover_cache = {}
        self._category_previews = {}
        self._legacy_previews = {}
        self._relocation_previews = {}
        self._rename_previews = {}
        self._restore_previews = {}

    def _initialize_offline_database(self, db):
        db.execute('CREATE TABLE IF NOT EXISTS runtime_metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)')

    def _legacy_details(self, source):
        source = Path(source).expanduser().resolve()
        if not source.is_dir() or source == self.data_dir:
            raise ValueError('Choose the previous SmartSort application folder, not the current data folder.')
        database = source / 'embeddings.db'
        categories_file = source / CATEGORIES_FILE
        if not database.is_file() and not categories_file.is_file():
            raise ValueError('This folder has no SmartSort database or category definitions.')
        categories, preferences = {}, {}
        if categories_file.is_file():
            categories = json.loads(categories_file.read_text(encoding='utf-8-sig'))
            if not isinstance(categories, dict) or any(not isinstance(k, str) or sanitize_name(k) != k or not isinstance(v, str) for k, v in categories.items()):
                raise ValueError('The previous category definitions are invalid.')
        preferences_file = source / 'preferences.json'
        if preferences_file.is_file():
            preferences = json.loads(preferences_file.read_text(encoding='utf-8-sig'))
            if not isinstance(preferences, dict) or len(json.dumps(preferences).encode()) > 65536:
                raise ValueError('The previous preferences are invalid or too large.')
        if not preferences.get('output_folder') and (source / 'sorted_output').is_dir():
            preferences['output_folder'] = str((source / 'sorted_output').resolve())
        counts = dict(people=0, categories=len(categories), photos_indexed=0)
        if database.is_file():
            if database.is_symlink() or database.stat().st_size > 512 * 1024 * 1024:
                raise ValueError('The previous database is unavailable or larger than the supported metadata limit.')
            with self._runtime_sqlite(database, readonly=True) as db:
                objects = db.execute('SELECT type,name,sql FROM sqlite_master').fetchall()
                if any(kind in ('view','trigger') or (sql and 'VIRTUAL TABLE' in sql.upper()) for kind, _, sql in objects):
                    raise ValueError('The previous database contains unsupported objects.')
                tables = {name for kind,name,_ in objects if kind == 'table'}
                if not {'embeddings','outputs'}.issubset(tables):
                    raise ValueError('This is not a supported SmartSort database.')
                db.execute('SELECT model_key,file_hash,dimension,vector FROM embeddings LIMIT 0')
                db.execute('SELECT output_root,file_hash,relative_path FROM outputs LIMIT 0')
                if db.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                    raise ValueError('The previous database failed its integrity check.')
                counts['photos_indexed'] = db.execute('SELECT COUNT(*) FROM ' + ('output_files' if 'output_files' in tables else 'outputs')).fetchone()[0]
                if 'family_members' in tables:
                    counts['people'] = db.execute('SELECT COUNT(*) FROM family_members').fetchone()[0]
                if 'category_ops' in tables and db.execute("SELECT 1 FROM category_ops WHERE phase NOT IN ('complete','restored') LIMIT 1").fetchone():
                    raise ValueError('Finish Undo for the interrupted category change in the previous library before importing it.')
                if 'rename_moves' in tables:
                    for root, relative in db.execute('SELECT output_root,stage_relative FROM rename_moves'):
                        if self._safe_tracked_path(root, relative) is not None:
                            raise ValueError('Finish Undo for the interrupted rename in the previous library before importing it.')
        return source, categories, preferences, counts

    def _legacy_signature(self, source):
        rows = []
        for name in ('embeddings.db', 'embeddings.db-wal', CATEGORIES_FILE, 'preferences.json'):
            path = Path(source) / name
            rows.append((name, self._fingerprint(path) if path.exists() else None))
        return hashlib.sha256(repr(rows).encode()).hexdigest()

    def _stage_legacy_files(self, source, stage, event=None):
        source, categories, preferences, counts = self._legacy_details(source)
        before = self._legacy_signature(source)
        stage = Path(stage)
        stage.mkdir(parents=True, exist_ok=True)
        if (source / 'embeddings.db').is_file():
            with self._runtime_sqlite(source / 'embeddings.db', readonly=True) as original, self._runtime_sqlite(stage / 'embeddings.db') as destination:
                version = original.execute('PRAGMA data_version').fetchone()[0]
                original.backup(destination, pages=128, progress=lambda *_: _cancelled(event))
                if original.execute('PRAGMA data_version').fetchone()[0] != version:
                    raise OSError('The previous library changed during migration. Close its window and retry.')
        else:
            with self._runtime_sqlite(stage / 'embeddings.db'):
                pass
        _atomic_json(stage / CATEGORIES_FILE, categories)
        _atomic_json(stage / 'preferences.json', preferences)
        for name, spec in FACE_MODELS.items():
            old_model = source / 'models' / name
            if old_model.is_file() and not old_model.is_symlink() and old_model.stat().st_size == spec['size'] and self.get_file_hash(old_model, event) == spec['sha256']:
                target = stage / 'models' / name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(old_model, target)
        if self._legacy_signature(source) != before:
            raise OSError('The previous application data changed during migration. Close its window and retry.')
        return dict(counts=counts, preferences=preferences, categories=categories)

    def inspect_legacy_data(self, source, cancel_event=None):
        with self._exclusive():
            source, categories, preferences, counts = self._legacy_details(source)
            _cancelled(cancel_event)
            with self._connect() as db:
                current_counts = self._backup_counts(db, self.categories)
            token = uuid.uuid4().hex
            self._legacy_previews = {token: dict(source=str(source), signature=self._legacy_signature(source), created=time.monotonic())}
            return dict(token=token, name=source.name, source=str(source), counts=counts,
                        current_counts=current_counts, replaces_existing=True,
                        warnings=['Close the previous SmartSort window before importing.',
                                  'This replaces the current app metadata after making a safety backup. Full photographs and model weights are not relocated.',
                                  'The imported destination is preserved when available; old Undo history is retired.'])

    def _archive_runtime_actions(self, db, root=None):
        where = ' WHERE output_root=?' if root is not None else ''
        args = (root,) if root is not None else ()
        for output, kind, label, created in db.execute('SELECT output_root,kind,label,created FROM action_journal' + where, args).fetchall():
            db.execute('INSERT INTO activity_events(output_root,kind,label,created,details) VALUES(?,?,?,?,?)',
                       (output, kind, label, created, json.dumps(dict(archived=True))))
        db.execute('DELETE FROM action_journal' + where, args)
        for table in ('rename_moves','category_moves','category_ops'):
            found = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if not found:
                continue
            columns = {row[1] for row in db.execute('PRAGMA table_info("' + table + '")')}
            if root is None:
                db.execute('DELETE FROM "' + table + '"')
            elif 'output_root' in columns:
                db.execute('DELETE FROM "' + table + '" WHERE output_root=?', (root,))

    def _check_runtime_restore_ready(self):
        category_check = getattr(self, '_check_category_restore_ready', None)
        if category_check:
            category_check()
        with self._connect() as db:
            for root, relative in db.execute('SELECT output_root,stage_relative FROM rename_moves'):
                if self._safe_tracked_path(root, relative) is not None:
                    raise ValueError('Finish Undo for the interrupted rename before changing library metadata.')

    def _restore_import_recovery(self):
        marker = self.data_dir / 'legacy_import_pending.json'
        if not marker.is_file():
            return False
        payload = json.loads(marker.read_text(encoding='utf-8'))
        token = payload.get('token', '')
        if not re.fullmatch(r'[0-9a-f]{32}', token):
            raise ValueError('Invalid legacy-import recovery record; preserve the data folder for recovery.')
        recovery = self.data_dir / 'migration_recovery' / token
        if not (recovery / 'before.db').is_file():
            raise OSError('The interrupted import needs its retained metadata recovery files.')
        with self._runtime_sqlite(recovery / 'before.db', readonly=True) as source, self._connect() as live:
            source.backup(live)
        for name in (CATEGORIES_FILE, 'preferences.json'):
            value = json.loads((recovery / ('before-' + name)).read_text(encoding='utf-8'))
            if name == CATEGORIES_FILE:
                _atomic_json(self.categories_path, value)
            else:
                self._replace_preferences(value)
        marker.unlink()
        shutil.rmtree(recovery)
        return True

    def import_legacy_data(self, token, cancel_event=None, progress_callback=None):
        plan = self._legacy_previews.get(str(token))
        if not plan or time.monotonic() - plan['created'] > 600:
            raise ValueError('The import preview expired. Select the previous folder again.')
        with self._exclusive():
            self._check_runtime_restore_ready()
            source = Path(plan['source'])
            if self._legacy_signature(source) != plan['signature']:
                raise ValueError('The previous data changed after the preview. Select it again.')
            token = uuid.uuid4().hex
            recovery = self.data_dir / 'migration_recovery' / token
            recovery.mkdir(parents=True)
            marker = self.data_dir / 'legacy_import_pending.json'
            try:
                _cancelled(cancel_event)
                details = self._stage_legacy_files(source, recovery / 'incoming', cancel_event)
                if progress_callback:
                    progress_callback(1, 3, 'Preparing previous application data')
                safety = self._create_library_backup_unlocked(self.data_dir / 'backups' / ('SmartSort_before_import_' + token[:12] + '.zip'), cancel_event)
                with self._connect() as old, self._runtime_sqlite(recovery / 'before.db') as saved:
                    old.backup(saved, pages=128, progress=lambda *_: _cancelled(cancel_event))
                _atomic_json(recovery / ('before-' + CATEGORIES_FILE), self.categories)
                _atomic_json(recovery / 'before-preferences.json', self.get_preferences())
                _cancelled(cancel_event)
                _atomic_json(marker, dict(token=token, created=time.time()))
                preferences = dict(details['preferences'])
                preferences['strict_offline'] = self.strict_offline
                try:
                    with self._runtime_sqlite(recovery / 'incoming' / 'embeddings.db', readonly=True) as old, self._connect() as live:
                        old.backup(live)
                    _atomic_json(self.categories_path, details['categories'])
                    self._replace_preferences(preferences)
                    self.categories = dict(details['categories'])
                    self._initialize_database()
                    with self._connect() as db:
                        self._archive_runtime_actions(db)
                    for name, spec in FACE_MODELS.items():
                        staged = recovery / 'incoming' / 'models' / name
                        target = self.data_dir / 'models' / name
                        if staged.is_file() and not target.exists():
                            target.parent.mkdir(exist_ok=True)
                            shutil.copyfile(staged, target)
                    _atomic_json(self.data_dir / 'migration_v1_5_1.json', dict(source=str(source), created=time.time(), version=VERSION))
                    marker.unlink()
                except Exception:
                    self._restore_import_recovery()
                    self.categories = self.load_categories()
                    self._initialize_database()
                    raise
                self._text_cache = self._concept_cache = None
                self._dynamic_concepts_cache = None
                self._album_cover_cache = {}
                self._rename_previews = self._restore_previews = {}
                self._legacy_previews = self._relocation_previews = {}
                self._face_detector = self._face_recognizer = self._cv = None
                self._category_previews = {}
                self._after_metadata_restore()
                if progress_callback:
                    progress_callback(3, 3, 'Previous library metadata imported')
                return dict(imported=True, backup_path=safety['path'], output_folder=self.default_output(),
                            warnings=['Previous data files and photo originals were preserved.',
                                      'Old Undo history was retired; current photo files were not moved.'])
            finally:
                if recovery.exists() and not marker.exists():
                    shutil.rmtree(recovery)

    def _relocation_rows(self, db, root):
        rows = db.execute('SELECT relative_path,file_hash FROM output_files WHERE output_root=? ORDER BY relative_path',
                          (self._output_key(root),)).fetchall()
        if sum(self._visible_relative(row[0]) for row in rows) > MAX_SCAN_IMAGES or len(rows) > MAX_SCAN_IMAGES * 3:
            raise ValueError('Library relocation supports up to 5,000 visible photos and their retained recovery files.')
        signature = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
        return rows, signature

    def preview_library_relocation(self, output_folder, new_root, cancel_event=None, progress_callback=None):
        old = Path(output_folder).expanduser().resolve()
        destination = Path(new_root).expanduser().resolve()
        if old == destination or _inside(destination, old) or _inside(old, destination):
            raise ValueError('Choose a separate new library location outside the old library.')
        if not destination.is_dir() or Path(new_root).is_symlink():
            raise ValueError('First move or copy the complete photo library to an existing real folder, then select it here.')
        with self._exclusive(), self._connect() as db:
            self._check_runtime_restore_ready()
            if db.execute('SELECT 1 FROM output_files WHERE output_root=? LIMIT 1', (self._output_key(destination),)).fetchone():
                raise ValueError('The new folder already has separately tracked library data. Choose a new destination.')
            rows, signature = self._relocation_rows(db, old)
            if not rows:
                raise ValueError('The current library has no tracked photographs to relocate.')
            verified = []
            for index, (relative, digest) in enumerate(rows):
                _cancelled(cancel_event)
                path = self._safe_tracked_path(destination, relative)
                if path is None or self.get_file_hash(path, cancel_event) != digest:
                    raise ValueError(f'The new folder is missing or has changed this library file: {relative}')
                verified.append((relative, digest, self._fingerprint(path)))
                if progress_callback:
                    progress_callback(index + 1, len(rows), 'Verifying copied library photos and recovery files')
            token = uuid.uuid4().hex
            self._relocation_previews = {token: dict(old=str(old), new=str(destination), created=time.monotonic(), signature=signature, files=verified)}
            return dict(token=token, old_root=str(old), new_root=str(destination),
                        photos_verified=sum(self._visible_relative(row[0]) for row in rows),
                        recovery_verified=sum(not self._visible_relative(row[0]) for row in rows),
                        warnings=['Only metadata is rebound. Photo files are not moved or deleted by this action.',
                                  'The entire library, including recovery files, must already be at the new location.',
                                  'Previous Undo history is retired; originals at any other locations remain unchanged.'])

    def relocate_library(self, token, cancel_event=None, progress_callback=None):
        plan = self._relocation_previews.get(str(token))
        if not plan or time.monotonic() - plan['created'] > 600:
            raise ValueError('This relocation preview expired. Verify the destination again.')
        old, new = Path(plan['old']), Path(plan['new'])
        marker = self.data_dir / 'library_relocation_pending.json'
        preferences = self.get_preferences()
        with self._exclusive():
            self._check_runtime_restore_ready()
            with self._connect() as db:
                rows, signature = self._relocation_rows(db, old)
                if signature != plan['signature']:
                    raise ValueError('The source library changed since the preview. Verify it again.')
                for index, (relative, digest, stamp) in enumerate(plan['files']):
                    _cancelled(cancel_event)
                    path = self._safe_tracked_path(new, relative)
                    if path is None or self._fingerprint(path) != stamp or self.get_file_hash(path, cancel_event) != digest:
                        raise ValueError('The destination changed since the preview. Verify it again.')
                    if progress_callback:
                        progress_callback(index + 1, len(rows), 'Confirming the new library location')
            safety = self._create_library_backup_unlocked(self.data_dir / 'backups' / ('SmartSort_before_relocation_' + uuid.uuid4().hex[:12] + '.zip'), cancel_event)
            _cancelled(cancel_event)
            _atomic_json(marker, dict(token=str(token), old=str(old), new=str(new)))
            try:
                with self._connect() as db:
                    db.execute('BEGIN IMMEDIATE')
                    for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
                        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
                            raise ValueError('Unexpected library table name.')
                        columns = {r[1] for r in db.execute('PRAGMA table_info("' + name + '")')}
                        if 'output_root' in columns:
                            db.execute('UPDATE "' + name + '" SET output_root=? WHERE output_root=?',
                                       (self._output_key(new), self._output_key(old)))
                    self._archive_runtime_actions(db, self._output_key(new))
                    db.execute('INSERT OR REPLACE INTO runtime_metadata VALUES(?,?)', ('last_relocation', str(token)))
                    changed = dict(preferences, output_folder=str(new))
                    self._replace_preferences(changed)
                marker.unlink()
            except Exception:
                # The SQLite context has already rolled back; recover preference
                # location from its durable commit token if commit did succeed.
                self._recover_relocation_preferences()
                raise
            self._album_cover_cache = {}
            self._rename_previews = self._restore_previews = self._relocation_previews = {}
            self._category_previews = {}
            self._after_metadata_restore()
            with self._connect() as db:
                self._log_activity(db, new, 'relocate', 'Changed the library location; photo files stayed intact', dict(count=len(rows)))
            return dict(relocated=True, output_folder=str(new), photos_unchanged=True, backup_path=safety['path'],
                        warnings=['Previous Undo history was retired. Source-photo paths outside this library were not changed.'])

    def _recover_relocation_preferences(self):
        marker = self.data_dir / 'library_relocation_pending.json'
        if not marker.is_file():
            return False
        payload = json.loads(marker.read_text(encoding='utf-8'))
        with self._connect() as db:
            committed = db.execute('SELECT value FROM runtime_metadata WHERE key=?', ('last_relocation',)).fetchone()
        destination = payload['new'] if committed and committed[0] == payload['token'] else payload['old']
        changed = self.get_preferences()
        changed['output_folder'] = destination
        self._replace_preferences(changed)
        marker.unlink()
        return True

    def _finish_runtime_setup(self):
        recovered = self._restore_import_recovery()
        if recovered:
            self.categories = self.load_categories()
            self._initialize_database()
            self._runtime_notices.append('Recovered the previous metadata after an interrupted legacy import.')
        if self._recover_relocation_preferences():
            self._runtime_notices.append('Recovered the selected library location after an interrupted update.')
        self.startup_warnings.extend(getattr(self, '_runtime_notices', []))


class PeopleDiscoveryFeatures:
    """Face-aware organization without inferring an identity from a visual cluster."""

    FACE_PRESENCE_RECIPE = 'yunet2023mar-sface2021dec-rgb1600-min32-v1'
    AUTO_FACE_DISCOVERY_LIMIT = 24

    def _initialize_people_discovery(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS face_presence (
                file_hash TEXT NOT NULL, recipe TEXT NOT NULL, face_count INTEGER NOT NULL,
                checked_at REAL NOT NULL, PRIMARY KEY(file_hash,recipe));
        ''')

    def format_support(self):
        return dict(avif=AVIF_AVAILABLE, heif=HEIF_AVAILABLE,
                    extensions=list(VALID_EXTENSIONS))

    def _save_face_presence(self, db, digest, count):
        db.execute('INSERT OR REPLACE INTO face_presence VALUES(?,?,?,?)',
                   (digest, self.FACE_PRESENCE_RECIPE, max(0, int(count)), time.time()))

    def get_discovery_people_hints(self, output_folder):
        """A cheap cached summary. Faces present does not mean one shared identity."""
        output = Path(output_folder).expanduser().resolve()
        groups = self.get_discovered_clusters(output)
        with self._connect() as db:
            tracked = {r['path']: r['file_hash'] for r in self._visible_records(db, output)}
            counts = dict(db.execute('SELECT file_hash,face_count FROM face_presence WHERE recipe=?',
                                      (self.FACE_PRESENCE_RECIPE,)))
        result = {}
        for group, paths in groups.items():
            known = [counts[tracked[path]] for path in paths if path in tracked and tracked[path] in counts]
            positive = sum(count > 0 for count in known)
            kind = ('people' if positive and positive / len(known) >= .6 else
                    'mixed' if positive else 'unknown')
            result[group] = dict(checked=len(known), photos_with_faces=positive,
                face_count=sum(known), total=len(paths), kind=kind, errors=[],
                identity_confirmed=False)
        return result

    def _discovery_face_candidates(self, db, output, group=None):
        groups = self.get_discovered_clusters(output)
        if group is not None and group not in groups:
            raise ValueError('This discovery is no longer available. Refresh and choose again.')
        tracked = {r['path']: r for r in self._visible_records(db, output)}
        seen, candidates = set(), []
        selected_groups = {group: groups[group]} if group is not None else groups
        batches = []
        for name, paths in selected_groups.items():
            records = [tracked[path] for path in paths if path in tracked]
            if group is None and name != UNCATEGORIZED and len(records) > 3:
                # Existing CLIP embeddings choose varied representatives without
                # running a model simply to inspect a discovery card.
                embedded = [(row, self._cached_embedding(db, row['file_hash'])) for row in records]
                usable = [(row, vector) for row, vector in embedded if vector is not None]
                if len(usable) > 3:
                    matrix = np.asarray([v for _, v in usable], dtype=np.float32)
                    centre = matrix.mean(axis=0)
                    centre /= max(float(np.linalg.norm(centre)), 1e-8)
                    chosen = [int(np.argmax(matrix @ centre))]
                    while len(chosen) < 3:
                        nearest = (matrix @ matrix[chosen].T).max(axis=1)
                        nearest[chosen] = 2.0
                        chosen.append(int(np.argmin(nearest)))
                    records = [usable[i][0] for i in chosen]
                else:
                    records = records[:3]
            if group is None and name == UNCATEGORIZED:
                batches.extend([[row] for row in records])
            else:
                batches.append(records)
        # Visit each group's first representative before its second and third.
        for index in range(max((len(batch) for batch in batches), default=0)):
            for batch in batches:
                if index >= len(batch):
                    continue
                row = batch[index]
                if row['file_hash'] not in seen:
                    seen.add(row['file_hash'])
                    candidates.append(row)
        return candidates

    def _analyze_discovery_people(self, output, group=None, event=None, progress=None, budget=None):
        report = dict(face_photos_checked=0, face_cache_hits=0, photos_with_faces=0,
                      face_count=0, face_remaining=0, errors=[], cancelled=False)
        groups = self.get_discovered_clusters(output)
        if sum(map(len, groups.values())) > MAX_SCAN_IMAGES:
            raise ValueError('Face discovery supports up to 5,000 discovery photos.')
        maximum = MAX_SCAN_IMAGES if budget is None else max(0, min(int(budget), MAX_SCAN_IMAGES))
        with self._connect() as db:
            records = self._discovery_face_candidates(db, output, group)
            pending = []
            for row in records:
                count = db.execute('SELECT face_count FROM face_presence WHERE file_hash=? AND recipe=?',
                                    (row['file_hash'], self.FACE_PRESENCE_RECIPE)).fetchone()
                if count is None:
                    pending.append(row)
                else:
                    report['face_cache_hits'] += 1
                    report['photos_with_faces'] += count[0] > 0
                    report['face_count'] += count[0]
            report['face_remaining'] = len(pending)
            if not pending or maximum == 0:
                return report
            try:
                _cancelled(event)
                if progress:
                    progress(0, min(len(pending), maximum), 'Checking discoveries for faces')
                # Model absence is reported once and does not affect copied files.
                self._ensure_face_models(event)
                for index, row in enumerate(pending[:maximum]):
                    _cancelled(event)
                    try:
                        before = self._fingerprint(row['path'])
                        if self.get_file_hash(row['path'], event) != row['file_hash']:
                            raise OSError('The photo changed. Rescan it before checking its faces.')
                        faces = self._extract_faces(row['path'], event)
                        if self._fingerprint(row['path']) != before or self.get_file_hash(row['path'], event) != row['file_hash']:
                            raise OSError('The photo changed during face analysis; no result was saved.')
                        self._save_face_presence(db, row['file_hash'], len(faces))
                        db.commit()
                        report['face_photos_checked'] += 1
                        report['photos_with_faces'] += bool(faces)
                        report['face_count'] += len(faces)
                    except ScanCancelled:
                        raise
                    except (OSError, ValueError, RuntimeError) as exc:
                        report['errors'].append(dict(path=row['path'], stage='face discovery', error=str(exc)))
                    if progress:
                        progress(index + 1, min(len(pending), maximum), 'Face evidence saved; identities need your confirmation')
            except ScanCancelled:
                report['cancelled'] = True
            except Exception as exc:
                report['errors'].append(dict(path='', stage='face discovery', error=str(exc)))
            report['face_remaining'] = max(0, len(pending) - report['face_photos_checked'])
        return report

    def analyze_discovery_people(self, output_folder, group=None, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        with self._exclusive():
            return self._analyze_discovery_people(output, group, cancel_event, progress_callback)

    def _safe_discovery_people(self, output, event=None, progress=None, budget=None):
        """Optional face hints may fail without invalidating completed photo copies."""
        try:
            return self._analyze_discovery_people(output, event=event, progress=progress, budget=budget)
        except ScanCancelled:
            return dict(cancelled=True, errors=[])
        except Exception as exc:
            self.logger.warning('Optional discovery face analysis could not finish: %s', exc)
            return dict(cancelled=False, errors=[dict(path='', stage='face discovery', error=str(exc))])

    def _union_person_records(self, db, output, records, member_id, event=None, progress=None):
        key = self._output_key(output)
        if not db.execute('SELECT 1 FROM family_members WHERE id=?', (member_id,)).fetchone():
            raise ValueError('This person is no longer registered.')
        previous, matches = {}, {}
        records = list({r['file_hash']: r for r in records}.values())
        report = dict(updated=0, errors=[], cancelled=False)
        try:
            for index, row in enumerate(records):
                _cancelled(event)
                digest = row['file_hash']
                if self.get_file_hash(row['path'], event) != digest:
                    report['errors'].append(dict(path=row['path'], error='The photograph changed. Refresh and retry.'))
                    continue
                manual = self._manual_people(db, output, digest)
                old_matches = [dict(member_id=r[0], score=float(r[1])) for r in db.execute(
                    'SELECT member_id,score FROM family_matches WHERE output_root=? AND file_hash=?', (key, digest))]
                current = set(manual if manual is not None else [r['member_id'] for r in old_matches])
                if manual is None or member_id not in current:
                    previous[digest] = manual
                    matches[digest] = old_matches
                    current.add(member_id)
                    db.execute('INSERT OR REPLACE INTO photo_people_overrides VALUES(?,?,?,?)',
                               (key, digest, json.dumps(sorted(current)), time.time()))
                    db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)', (key, digest, member_id, 1.0))
                    report['updated'] += 1
                if progress:
                    progress(index + 1, len(records), 'Adding reviewed photos to this person')
        except ScanCancelled:
            report['cancelled'] = True
        finally:
            # One transaction covers metadata and its Undo journal, even if a
            # cancellable multi-photo selection finishes only partly.
            if previous:
                self._record_action(db, output, 'people', dict(previous=previous, matches=matches,
                                    label=f'Add {len(previous)} reviewed photo(s) to a person'))
        return report

    def add_photos_to_person(self, output_folder, paths, member_id, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            records = self._management_records(db, output, paths, cancel_event)
            return self._union_person_records(db, output, records, str(member_id), cancel_event, progress_callback)

    def associate_approved_references(self, output_folder, member_id, reference_hashes):
        """Only explicitly approved reference photos gain a tag, not their whole group."""
        hashes = set(reference_hashes)
        if len(hashes) > MAX_FAMILY_REFERENCES or any(not isinstance(d, str) or not re.fullmatch('[0-9a-f]{64}', d) for d in hashes):
            raise ValueError('Reference evidence changed. Review the selected faces again.')
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            approved = {r[0] for r in db.execute('SELECT file_hash FROM family_references WHERE member_id=?', (member_id,))}
            if not hashes <= approved:
                raise ValueError('Save the approved references before associating their photographs.')
            records = [r for r in self._visible_records(db, output) if r['file_hash'] in hashes]
            return self._union_person_records(db, output, records, str(member_id))

    @staticmethod
    def _match_family_faces(faces, profiles, threshold=FACE_THRESHOLD, margin=FACE_MARGIN):
        """Require two supporting references; two-photo profiles use stricter gates.

        The small extra margin is an engineering precaution, not a calibrated
        accuracy estimate. More references never bypass the competing-ID check.
        """
        recognized = {}
        for face in faces:
            feature = ImageSorterEngine._validate_face_feature(face['feature'] if isinstance(face, dict) else face)
            candidates = []
            for profile in profiles:
                refs = np.asarray(profile['features'], dtype=np.float32)
                if len(refs) < MIN_FAMILY_REFERENCES:
                    continue
                scores = np.sort(refs @ feature)
                best, second = float(scores[-1]), float(scores[-2])
                candidates.append(((best + second) / 2, second, str(profile['id']), len(refs)))
            candidates.sort(reverse=True)
            if not candidates:
                continue
            score, second, member_id, references = candidates[0]
            runner_up = candidates[1][0] if len(candidates) > 1 else -1.0
            effective = min(.95, float(threshold) + (.04 if references == 2 else 0.0))
            second_min = effective - (.04 if references == 2 else .08)
            gap = float(margin) + (.02 if references == 2 else 0.0)
            if score >= effective and second >= second_min and score - runner_up >= gap:
                recognized[member_id] = max(recognized.get(member_id, -1.0), score)
        return [dict(member_id=k, score=round(float(v), 6)) for k, v in sorted(recognized.items())]

    @staticmethod
    def _family_signature(profiles, threshold):
        h = hashlib.sha256(f'SFace2021dec|YuNet2023mar|1600px|min32|two-ref-v2|{threshold:.6f}|{FACE_MARGIN}'.encode())
        for profile in profiles:
            h.update(profile['id'].encode())
            h.update(np.asarray(profile['features'], dtype='<f4').tobytes())
        return h.hexdigest()


class CategoryManagementFeatures:
    """Category definitions and safe, journaled changes to managed output copies."""

    def _initialize_category_management(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS category_ui (
                output_root TEXT NOT NULL, name TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(output_root,name));
            CREATE TABLE IF NOT EXISTS category_settings (
                output_root TEXT PRIMARY KEY, hide_empty INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS category_ops (
                run_id TEXT PRIMARY KEY, output_root TEXT NOT NULL, phase TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS category_moves (
                run_id TEXT NOT NULL, ordinal INTEGER NOT NULL, output_root TEXT NOT NULL,
                old_relative TEXT NOT NULL, new_relative TEXT NOT NULL, file_hash TEXT NOT NULL,
                state TEXT NOT NULL, PRIMARY KEY(run_id,ordinal));
        ''')
        self._refresh_category_recovery_notice(db)

    def _refresh_category_recovery_notice(self, db):
        pending = db.execute("SELECT COUNT(*) FROM category_ops WHERE phase NOT IN ('complete','restored')").fetchone()[0]
        notice = 'An interrupted category change has recovery information. Select its library and use Undo before restoring metadata.'
        if pending:
            if notice not in self.startup_warnings:
                self.startup_warnings.append(notice)
        else:
            self.startup_warnings[:] = [value for value in self.startup_warnings if value != notice]

    def _check_category_restore_ready(self):
        with self._connect() as db:
            pending = db.execute("SELECT 1 FROM category_ops WHERE phase NOT IN ('complete','restored') LIMIT 1").fetchone()
        if pending:
            raise ValueError('Use Undo to finish recovery of the interrupted category change before restoring metadata.')

    @staticmethod
    def _regular_category_name(raw):
        value = sanitize_name(raw)
        if value.casefold() in {'family', 'others'}:
            raise ValueError('People and Others are built-in views. Manage an ordinary album instead.')
        return value

    def _category_paths(self, output, name, strict=False):
        directory = self._subdirectory(output, [self.category_folder(name)])
        if not directory.exists():
            return []
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError('The category location is not an ordinary folder.')
        paths, extra = [], []
        for path in sorted(directory.iterdir(), key=lambda p: (p.name.casefold(), p.name)):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in VALID_EXTENSIONS:
                paths.append(str(path))
            else:
                extra.append(path.name)
        if strict and extra:
            raise ValueError('This category contains subfolders or non-photo files. Move those items separately '
                             'before renaming, merging, or deleting the category. No files have been changed.')
        if len(paths) > MAX_SCAN_IMAGES:
            raise ValueError(f'Category changes support at most {MAX_SCAN_IMAGES:,} photos at a time.')
        return paths

    def category_state(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        names = set(self.categories)
        for name in self.get_output_categories(output):
            try:
                if self._regular_category_name(name) == name:
                    names.add(name)
            except ValueError:
                continue
        with self._connect() as db:
            pins = dict(db.execute('SELECT name,pinned FROM category_ui WHERE output_root=?',
                                   (self._output_key(output),)))
            row = db.execute('SELECT hide_empty FROM category_settings WHERE output_root=?',
                             (self._output_key(output),)).fetchone()
        items = []
        for name in names:
            try:
                count = len(self._category_paths(output, name))
                error = ''
            except (ValueError, OSError) as exc:
                count, error = 0, str(exc)
            items.append(dict(name=name, display=self.category_display(name), folder=self.category_folder(name),
                              description=self.categories.get(name, ''), count=count,
                              pinned=bool(pins.get(name)), is_default=name in DEFAULT_CATEGORIES,
                              is_registered=name in self.categories, error=error))
        return dict(categories=sorted(items, key=lambda r: (not r['pinned'], r['display'].casefold())),
                    hide_empty=bool(row[0]) if row else False)

    def set_category_preferences(self, output_folder, name=None, pinned=None, hide_empty=None):
        output = self.validate_paths([], output_folder)
        if pinned is not None and type(pinned) is not bool:
            raise ValueError('Pinned must be true or false.')
        if hide_empty is not None and type(hide_empty) is not bool:
            raise ValueError('Hide empty must be true or false.')
        with self._exclusive(), self._connect() as db:
            key = self._output_key(output)
            if pinned is not None:
                clean = self._regular_category_name(name)
                if clean not in self.categories and not self._subdirectory(output, [self.category_folder(clean)]).is_dir():
                    raise ValueError('This category is no longer available.')
                old = db.execute('SELECT pinned FROM category_ui WHERE output_root=? AND name=?', (key, clean)).fetchone()
                previous = bool(old[0]) if old else False
                if previous != pinned:
                    db.execute('INSERT OR REPLACE INTO category_ui VALUES(?,?,?)', (key, clean, int(pinned)))
                    self._record_action(db, output, 'category_change', dict(mode='pin', name=clean,
                        previous=previous, desired=pinned, label=('Pin ' if pinned else 'Unpin ') + self.category_display(clean)))
            if hide_empty is not None:
                db.execute('INSERT OR REPLACE INTO category_settings VALUES(?,?)', (key, int(hide_empty)))
            db.commit()
        return self.category_state(output)

    @staticmethod
    def _category_signature(categories):
        return hashlib.sha256(json.dumps(categories, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()

    @staticmethod
    def _category_learning_rows(db, names):
        result = []
        for name in sorted(set(names)):
            result.extend([list(row) for row in db.execute(
                'SELECT model_key,file_hash,category,label,created FROM category_examples WHERE category=? '
                'ORDER BY model_key,file_hash,category', (name,))])
        return result

    @staticmethod
    def _category_row_signature(rows):
        return hashlib.sha256(json.dumps(sorted(rows), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

    def _category_auto_targets(self, db, records, excluded, event=None, progress=None):
        names, matrix = self.get_text_embeddings() if len(self.categories) > (excluded in self.categories) else ([], [])
        names, matrix = self._text_sorted_names(names, matrix)
        kept = [index for index, name in enumerate(names) if name != excluded]
        names = [names[index] for index in kept]
        matrix = np.asarray(matrix, dtype=np.float32)[kept] if kept else np.empty((0, 0), dtype=np.float32)
        raw = self.get_preferences().get('advanced_settings', {})
        threshold = float(raw.get('threshold', .25)) if isinstance(raw, dict) else .25
        if not np.isfinite(threshold) or not -1 <= threshold <= 1:
            threshold = .25
        targets = []
        for index, record in enumerate(records):
            _cancelled(event)
            target = 'Others'
            if names:
                vector = self._cached_embedding(db, record['file_hash'])
                if vector is None:
                    self.load_model(self.device_preference)
                    vector = self.get_image_embedding(record['path'])
                    if self.get_file_hash(record['path'], event) != record['file_hash']:
                        raise OSError('A photo changed while preparing automatic reorganization.')
                    self._save_embedding(db, record['file_hash'], vector)
                scores = self._category_scores(vector, names, matrix)
                best = int(np.argmax(scores))
                if float(scores[best]) >= threshold:
                    target = names[best]
            targets.append(target)
            if progress:
                progress(index + 1, len(records), 'Previewing destinations without moving photos')
        return targets

    def preview_category_change(self, output_folder, operation, name='', options=None,
                                cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        if operation not in ('create', 'edit', 'rename', 'merge', 'delete', 'reset_defaults'):
            raise ValueError('Choose a supported category action.')
        if options is not None and not isinstance(options, dict):
            raise ValueError('Category options must be an object.')
        options = dict(options or {})
        clean = '' if operation == 'reset_defaults' else self._regular_category_name(name)
        description = options.get('description')
        if description is not None:
            if not isinstance(description, str) or len(description) > 2000:
                raise ValueError('Use a category description of at most 2,000 characters.')
            description = description.strip()
        with self._exclusive(), self._connect() as db:
            _cancelled(cancel_event)
            known = clean in self.categories
            entries = self._category_name_entries()
            source_folder = self.category_folder(clean) if clean else ''
            source_dir = self._subdirectory(output, [source_folder]) if clean else None
            if operation not in ('create', 'reset_defaults') and not known and not source_dir.is_dir():
                raise ValueError('This category is no longer available.')
            target, target_folder, new_display = '', '', ''
            after = dict(self.categories)
            names_before = {clean: entries.get(clean)} if clean else {}
            names_after = dict(names_before)
            if operation == 'create':
                if known:
                    raise ValueError('That category already exists. Use Edit description or choose another name.')
                after[clean] = description or clean.replace('_', ' ')
                shown = ' '.join(str(name).split())
                if shown and shown != clean.replace('_', ' '):
                    # Keep the name exactly as typed; the folder uses it too when that folder is free.
                    shown = self._album_display_name(shown)
                    self._check_album_name_free(output, clean, shown, clean, check_disk=False)
                    try:
                        folder = folder_display_name(shown)
                        self._check_album_name_free(output, clean, shown, folder)
                    except ValueError:
                        folder = clean
                    names_after = {clean: dict(name=shown, folder=folder)}
                    new_display, target_folder = shown, folder
            elif operation == 'edit':
                after[clean] = description or clean.replace('_', ' ')
            elif operation == 'rename':
                # Only the shown name and the folder change. The album id, its learned
                # examples, pins and cover stay, so sorting keeps working the same way.
                new_display = self._album_display_name(options.get('new_name', ''))
                if new_display == self.category_display(clean):
                    raise ValueError('Enter a different album name.')
                target_folder = folder_display_name(new_display)
                if self._name_key(target_folder) == self._name_key(source_folder):
                    target_folder = source_folder  # only capital letters changed: keep the folder
                self._check_album_name_free(output, clean, new_display, target_folder, current_folder=source_folder)
                after[clean] = description or after.get(clean) or clean.replace('_', ' ')
                plain = new_display == clean.replace('_', ' ') and target_folder == clean
                names_after = {clean: None if plain else dict(name=new_display, folder=target_folder)}
                target = clean
            elif operation == 'merge':
                target = self._regular_category_name(options.get('target', ''))
                if target == clean or target not in self.categories:
                    raise ValueError('Choose another existing category as the merge destination.')
                after.pop(clean, None)
                names_after = {clean: None}
                target_folder = self.category_folder(target)
            elif operation == 'delete':
                disposition = options.get('disposition', 'others')
                if disposition not in ('others', 'category', 'auto'):
                    raise ValueError('Choose Others, another category, or automatic reorganization.')
                if disposition == 'category':
                    target = self._regular_category_name(options.get('target', ''))
                    if target == clean or target not in self.categories:
                        raise ValueError('Choose another existing category for these photographs.')
                    target_folder = self.category_folder(target)
                elif disposition == 'others':
                    target = target_folder = 'Others'
                after.pop(clean, None)
                names_after = {clean: None}
            else:
                for default, value in DEFAULT_CATEGORIES.items():
                    after.setdefault(default, value)
            destructive = operation in ('rename', 'merge', 'delete')
            paths = self._category_paths(output, clean, strict=destructive) if clean else []
            records = self._management_records(db, output, paths, cancel_event) if paths else []
            if operation == 'rename':
                targets = [target_folder] * len(records) if target_folder != source_folder else []
            elif destructive:
                if operation == 'delete' and options.get('disposition') == 'auto':
                    chosen = self._category_auto_targets(db, records, clean, cancel_event, progress_callback)
                    targets = ['Others' if t == 'Others' else self.category_folder(t) for t in chosen]
                else:
                    targets = [target_folder] * len(records)
            else:
                targets = []
            occupied, moves = {}, []
            for ordinal, (record, destination_name) in enumerate(zip(records, targets)):
                directory = self._subdirectory(output, [destination_name])
                if directory.exists() and not directory.is_dir():
                    raise ValueError('An automatic destination is occupied by a non-folder file.')
                if destination_name not in occupied:
                    occupied[destination_name] = {self._name_key(p.name) for p in directory.iterdir()} if directory.is_dir() else set()
                filename = Path(record['path']).name
                stem, ext = Path(filename).stem, Path(filename).suffix
                candidate, counter = filename, 1
                while self._name_key(candidate) in occupied[destination_name]:
                    candidate = f'{stem}_{counter}{ext}'
                    counter += 1
                occupied[destination_name].add(self._name_key(candidate))
                moves.append(dict(old_relative=record['relative'], new_relative=f'{destination_name}/{candidate}',
                                  file_hash=record['file_hash'], fingerprint=record['fingerprint']))
            touched = sorted({key for key in set(self.categories) | set(after)
                              if self.categories.get(key) != after.get(key)})
            # Merge/delete may change examples even for an unregistered folder.
            if destructive:
                touched = sorted(set(touched) | {clean} | ({target} if target and target != 'Others' else set()))
            if names_after != names_before:
                touched = sorted(set(touched) | set(names_after))
            now = time.monotonic()
            plans = {key: value for key, value in getattr(self, '_category_previews', {}).items()
                     if now - value['created'] <= 600}
            while len(plans) >= 8:
                plans.pop(next(iter(plans)))
            token = uuid.uuid4().hex
            renamed_folder = operation == 'rename' and target_folder != source_folder
            plan = dict(output=self._output_key(output), created=now, operation=operation, name=clean,
                        target=target, options=options, categories_signature=self._category_signature(self.categories),
                        categories_after=after, touched=touched, records=records, moves=moves,
                        source_existed=bool(source_dir and source_dir.is_dir()),
                        source_folder=source_folder, target_folder=target_folder,
                        names_before=names_before, names_after=names_after,
                        new_directories=sorted({Path(m['new_relative']).parts[0] for m in moves
                                                if not (output / Path(m['new_relative']).parts[0]).exists()}
                                               | ({target_folder} if renamed_folder and source_dir.is_dir() else set())))
            plans[token] = plan
            self._category_previews = plans

            def shown(folder):
                if folder == 'Others':
                    return 'Others'
                if operation in ('rename', 'create') and folder == target_folder:
                    return new_display or folder
                owner = self._folder_owner(folder)
                return self.category_display(owner) if owner else folder
            by_destination = {}
            for move in moves:
                key = shown(Path(move['new_relative']).parts[0])
                by_destination[key] = by_destination.get(key, 0) + 1
            warnings = ['Category definitions and learned category examples are shared by this app. '
                        'Only photo files in the selected library will be moved; other libraries stay in place.']
            if operation == 'rename':
                if renamed_folder:
                    warnings.insert(0, f'The folder "{source_folder}" becomes "{target_folder}". The album keeps its '
                                       'learned examples, so future scans still sort into it. Undo puts everything back.')
                else:
                    warnings.insert(0, 'Only the shown name changes; the folder keeps its name because only capital letters differ.')
            if operation == 'reset_defaults':
                warnings.append('Only missing default categories are restored. Existing descriptions are preserved.')
            if operation == 'delete' and options.get('disposition') == 'auto':
                warnings.append('Automatic destinations exclude the deleted category. Uncertain photos stay in Others; people tags are preserved.')
            return dict(token=token, operation=operation, name=clean, target=target, count=len(records),
                        display=self.category_display(clean) if clean else '', new_display=new_display,
                        target_display=(self.category_display(target) if target and target != 'Others' else target),
                        source_folder=source_folder, target_folder=target_folder,
                        changed=bool(touched or moves), destinations=by_destination, warnings=warnings,
                        added_defaults=[k for k in after if k not in self.categories] if operation == 'reset_defaults' else [],
                        items=[dict(path=r['path'], name=Path(r['path']).name) for r in records])

    def _category_metadata_payload(self, db, output, plan, run_id):
        touched = plan['touched']
        before = self._category_learning_rows(db, touched)
        operation, source, target = plan['operation'], plan['name'], plan['target']
        rows = {}
        for row in before:
            current = list(row)
            if current[2] == source and operation in ('merge', 'delete'):
                if operation == 'delete' and target in ('', 'Others'):
                    continue
                current[2] = target
            key = tuple(current[:3])
            if key in rows:
                current[3] = max(int(rows[key][3]), int(current[3]))
                current[4] = max(float(rows[key][4]), float(current[4]))
            rows[key] = current
        key = self._output_key(output)
        covers = [list(row) for row in db.execute('SELECT output_root,album_key,relative_path,file_hash,updated '
                                                  'FROM album_covers WHERE output_root=?', (key,))
                  if row[1] in {'category:' + n for n in touched}]
        pins = [list(row) for row in db.execute('SELECT output_root,name,pinned FROM category_ui WHERE output_root=?', (key,))
                if row[1] in touched]
        return dict(run_id=run_id, operation=operation, name=source, target=target, touched=touched,
                    before_defs={k: self.categories.get(k) for k in touched},
                    after_defs={k: plan['categories_after'].get(k) for k in touched},
                    learning_before=before, learning_after=list(rows.values()), covers_before=covers,
                    pins_before=pins, source_existed=plan['source_existed'], new_directories=plan['new_directories'],
                    source_folder=plan.get('source_folder') or source, target_folder=plan.get('target_folder', ''),
                    names_before=plan.get('names_before', {}), names_after=plan.get('names_after', {}),
                    label=self._category_change_label(plan))

    def _set_category_learning(self, db, names, rows):
        for name in names:
            db.execute('DELETE FROM category_examples WHERE category=?', (name,))
        db.executemany('INSERT OR REPLACE INTO category_examples VALUES(?,?,?,?,?)', rows)
        self._learned_vectors_cache = None

    def _commit_category_metadata(self, db, output, plan, payload):
        run_id, key = payload['run_id'], self._output_key(output)
        db.execute('UPDATE category_ops SET phase=? WHERE run_id=?', ('metadata_started', run_id))
        db.commit()
        try:
            self._write_categories(plan['categories_after'])
            self._set_category_name_entries(plan.get('names_after'))
            self._set_category_learning(db, payload['touched'], payload['learning_after'])
            operation, source, target = plan['operation'], plan['name'], plan['target']
            if operation == 'create' and source:
                self._write_learning_options({source: None})  # a new album also sorts by its description
            self._learning_cache = None
            if operation in ('merge', 'delete'):
                source_pin = db.execute('SELECT pinned FROM category_ui WHERE output_root=? AND name=?', (key, source)).fetchone()
                db.execute('DELETE FROM category_ui WHERE output_root=? AND name=?', (key, source))
                if target and target != 'Others' and source_pin and source_pin[0]:
                    db.execute('INSERT OR REPLACE INTO category_ui VALUES(?,?,?)', (key, target, 1))
                old_cover = db.execute('SELECT relative_path,file_hash,updated FROM album_covers WHERE output_root=? AND album_key=?',
                                       (key, 'category:' + source)).fetchone()
                db.execute('DELETE FROM album_covers WHERE output_root=? AND album_key=?', (key, 'category:' + source))
                if target and target != 'Others' and old_cover:
                    db.execute('INSERT OR IGNORE INTO album_covers VALUES(?,?,?,?,?)', (key, 'category:' + target, *old_cover))
            db.execute('DELETE FROM cluster_names WHERE output_root=?', (key,))
            self._text_cache = self._dynamic_concepts_cache = None
            self._album_cover_cache = {}
            db.execute('UPDATE category_ops SET phase=? WHERE run_id=?', ('complete', run_id))
            db.commit()
        except BaseException:
            # JSON uses atomic replacement; SQL is all-or-nothing. The durable
            # metadata_started phase accepts either JSON version during Undo.
            db.rollback()
            self._learned_vectors_cache = None
            raise

    def apply_category_change(self, output_folder, token, cancel_event=None, progress_callback=None):
        output = self.validate_paths([], output_folder)
        plan = getattr(self, '_category_previews', {}).get(str(token))
        if plan is None or plan['output'] != self._output_key(output) or time.monotonic() - plan['created'] > 600:
            raise ValueError('This category preview expired. Preview the change again.')
        report = dict(changed=0, moved=0, errors=[], cancelled=False, undo_available=False, completed=False)
        with self._exclusive(), self._connect() as db:
            _cancelled(cancel_event)
            if self._category_signature(self.categories) != plan['categories_signature']:
                raise ValueError('Category definitions changed since the preview. Preview again.')
            for name in plan['new_directories']:
                if (output / name).exists():
                    raise ValueError('A planned destination folder appeared after the preview. Preview again.')
            names_now = self._category_name_entries()
            if any(names_now.get(k) != v for k, v in plan.get('names_before', {}).items()):
                raise ValueError('Album names changed since the preview. Preview again.')
            if plan['name']:
                current = self._category_paths(output, plan['name'], strict=plan['operation'] in ('rename', 'merge', 'delete'))
                if set(current) != {r['path'] for r in plan['records']}:
                    raise ValueError('The category contents changed since the preview. Preview again.')
            for record in plan['records']:
                _cancelled(cancel_event)
                path = self._safe_tracked_path(output, record['relative'])
                if (path is None or self._fingerprint(path) != record['fingerprint']
                        or self.get_file_hash(path, cancel_event) != record['file_hash']):
                    raise ValueError('A photo changed since the preview. Preview again.')
            for move in plan['moves']:
                dest = output / move['new_relative']
                directory = self._subdirectory(output, list(Path(move['new_relative']).parts[:-1]))
                if directory.is_dir() and any(self._name_key(p.name) == self._name_key(dest.name) for p in directory.iterdir()):
                    raise ValueError('A planned filename became occupied. Preview the category change again.')
            self._category_previews.pop(str(token), None)
            if not plan['touched'] and not plan['moves']:
                report['completed'] = True
                return report
            run_id = uuid.uuid4().hex
            payload = self._category_metadata_payload(db, output, plan, run_id)
            self._record_action(db, output, 'category_change', payload)
            db.execute('INSERT INTO category_ops VALUES(?,?,?)', (run_id, self._output_key(output), 'moving'))
            for ordinal, move in enumerate(plan['moves']):
                db.execute('INSERT INTO category_moves VALUES(?,?,?,?,?,?,?)',
                           (run_id, ordinal, self._output_key(output), move['old_relative'], move['new_relative'], move['file_hash'], 'planned'))
            db.commit()
            report['undo_available'] = True
            try:
                for index, move in enumerate(plan['moves']):
                    _cancelled(cancel_event)
                    self._rename_entry(db, output, output / move['old_relative'], output / move['new_relative'],
                                       move['file_hash'], run_id, cancel_event)
                    db.execute('UPDATE category_moves SET state=? WHERE run_id=? AND ordinal=?', ('moved', run_id, index))
                    db.commit()
                    report['moved'] += 1
                    if progress_callback:
                        progress_callback(index + 1, len(plan['moves']), 'Updating category photo locations')
                _cancelled(cancel_event)
                same_folder = plan['operation'] == 'rename' and plan['target_folder'] == plan['source_folder']
                if plan['operation'] in ('rename', 'merge', 'delete') and not same_folder:
                    directory = self._subdirectory(output, [plan['source_folder']])
                    if directory.is_dir():
                        _retry_io(lambda: directory.rmdir(), cancel_event)
                    if plan['operation'] == 'rename' and plan['source_existed'] and not plan['moves']:
                        _retry_io(lambda: self._subdirectory(output, [plan['target_folder']]).mkdir(), cancel_event)
                self._commit_category_metadata(db, output, plan, payload)
                report['changed'], report['completed'] = 1, True
            except ScanCancelled:
                db.rollback()
                report['cancelled'] = True
            except Exception as exc:
                db.rollback()
                report['errors'].append(dict(path=plan['name'], error=str(exc)))
                self.logger.warning('Category change stopped; its journal can restore completed work: %s', exc)
            if not report['completed']:
                report['warnings'] = ['The category change did not finish. Completed file moves are retained and can be restored with Undo.']
            self._refresh_category_recovery_notice(db)
        return report

    def _update_category_move_journal(self, db, output, old_rel, new_rel, digest):
        db.execute('UPDATE category_moves SET state=? WHERE output_root=? AND old_relative=? '
                   'AND new_relative=? AND file_hash=? AND state=?',
                   ('moved', self._output_key(output), old_rel, new_rel, digest, 'planned'))

    def _undo_category_change(self, db, output, payload, event=None):
        key = self._output_key(output)
        if payload.get('mode') == 'pin':
            name = self._regular_category_name(payload['name'])
            current = db.execute('SELECT pinned FROM category_ui WHERE output_root=? AND name=?', (key, name)).fetchone()
            current_value = bool(current[0]) if current else False
            if current_value != bool(payload['desired']):
                # Avoid overwriting a later preference changed from another window.
                if current_value != bool(payload['previous']):
                    raise ValueError('This category pin was changed again. Refresh before Undo.')
            db.execute('INSERT OR REPLACE INTO category_ui VALUES(?,?,?)', (key, name, int(bool(payload['previous']))))
            return dict(errors=[])
        run_id = str(payload.get('run_id', ''))
        if not re.fullmatch(r'[0-9a-f]{32}', run_id):
            raise ValueError('This saved category action is invalid.')
        state = db.execute('SELECT phase FROM category_ops WHERE run_id=? AND output_root=?', (run_id, key)).fetchone()
        if state is None:
            raise ValueError('The category recovery record is missing.')
        touched = payload['touched']
        observed = {name: self.categories.get(name) for name in touched}
        allowed = [payload['before_defs']] if state[0] == 'moving' else [payload['before_defs'], payload['after_defs']]
        if observed not in allowed:
            raise ValueError('One of these categories was edited in another library. Undo that later category edit first.')
        current_learning = self._category_row_signature(self._category_learning_rows(db, touched))
        allowed_learning = {self._category_row_signature(payload['learning_before'])}
        if state[0] != 'moving':
            allowed_learning.add(self._category_row_signature(payload['learning_after']))
        if current_learning not in allowed_learning:
            raise ValueError('Approved examples for these categories changed afterward. Undo those newer changes first.')
        names_now = self._category_name_entries()
        names_seen = {k: names_now.get(k) for k in payload.get('names_after', {})}
        names_allowed = [payload.get('names_before', {})]
        if state[0] != 'moving':
            names_allowed.append(payload.get('names_after', {}))
        if names_seen not in names_allowed:
            raise ValueError('This album was renamed again afterwards. Undo the later rename first.')
        # An interrupted Undo is itself a pending file operation. Persist this
        # before the first reverse move so metadata restore cannot erase it.
        db.execute('UPDATE category_ops SET phase=? WHERE run_id=?', ('undo_moving', run_id))
        db.commit()
        self._refresh_category_recovery_notice(db)
        rows = db.execute('SELECT ordinal,old_relative,new_relative,file_hash,state FROM category_moves '
                          'WHERE run_id=? AND output_root=? ORDER BY ordinal DESC', (run_id, key)).fetchall()
        errors = []
        for ordinal, old_rel, new_rel, digest, moved_state in rows:
            _cancelled(event)
            try:
                for relative in (old_rel, new_rel):
                    parts = Path(relative).parts
                    if (Path(relative).is_absolute() or len(parts) != 2 or not self._visible_relative(relative)
                            or any(p in ('.', '..') for p in parts)):
                        raise ValueError('Invalid saved category photo location.')
                self._clear_rename_reservation(output, old_rel, run_id)
                self._clear_rename_reservation(output, new_rel, run_id)
                old = self._exact_managed_path(output, old_rel)
                new = self._exact_managed_path(output, new_rel)
                if old is not None:
                    if self.get_file_hash(old, event) != digest:
                        raise OSError('The original output name is occupied by another image; Undo will not overwrite it.')
                    if new is not None:
                        raise OSError('Both previous and new output copies exist. Move the extra file aside before Undo.')
                    self._move_tracking(db, output, output / new_rel, old, digest)
                else:
                    if new is None or self.get_file_hash(new, event) != digest:
                        raise OSError('The moved photo is missing or changed. Restore it before Undo.')
                    self._rename_entry(db, output, new, output / old_rel, digest, run_id, event)
                db.execute('UPDATE category_moves SET state=? WHERE run_id=? AND ordinal=?', ('restored', run_id, ordinal))
                db.commit()
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                db.rollback()
                errors.append(dict(path=new_rel, error=str(exc)))
        if errors:
            return dict(errors=errors)
        _cancelled(event)
        restored = dict(self.categories)
        for name, value in payload['before_defs'].items():
            if value is None:
                restored.pop(name, None)
            else:
                restored[name] = value
        # Set recovery phase before JSON replacement so an interrupted metadata
        # restoration accepts either the before or after state on the next Undo.
        db.execute('UPDATE category_ops SET phase=? WHERE run_id=?', ('undo_metadata', run_id))
        db.commit()
        try:
            self._write_categories(restored)
            self._set_category_name_entries(payload.get('names_before', {}))
            self._set_category_learning(db, touched, payload['learning_before'])
            for name in touched:
                db.execute('DELETE FROM category_ui WHERE output_root=? AND name=?', (key, name))
                db.execute('DELETE FROM album_covers WHERE output_root=? AND album_key=?', (key, 'category:' + name))
            db.executemany('INSERT OR REPLACE INTO category_ui VALUES(?,?,?)', payload['pins_before'])
            db.executemany('INSERT OR REPLACE INTO album_covers VALUES(?,?,?,?,?)', payload['covers_before'])
            if payload['source_existed'] and payload.get('name'):
                self._subdirectory(output, [payload.get('source_folder') or payload['name']]).mkdir(exist_ok=True)
            for name in payload.get('new_directories', []):
                try:
                    self._subdirectory(output, [name]).rmdir()
                except OSError:
                    pass
            renamed_to = payload.get('target_folder') or ''
            if payload.get('operation') == 'rename' and renamed_to and renamed_to != payload.get('source_folder'):
                try:
                    # The renamed folder may have been created later (by a move); remove it only when empty.
                    self._subdirectory(output, [renamed_to]).rmdir()
                except OSError:
                    pass
            self._text_cache = self._learned_vectors_cache = self._dynamic_concepts_cache = None
            self._album_cover_cache = {}
            db.execute('DELETE FROM cluster_names WHERE output_root=?', (key,))
            db.execute('UPDATE category_ops SET phase=? WHERE run_id=?', ('restored', run_id))
            self._refresh_category_recovery_notice(db)
        except BaseException:
            db.rollback()
            self._learned_vectors_cache = None
            raise
        return dict(errors=[])

    def export_category(self, output_folder, name, destination, cancel_event=None, progress_callback=None):
        clean = self._regular_category_name(name)
        output = self.validate_paths([], output_folder)
        paths = self._category_paths(output, clean)
        if not paths:
            raise ValueError('This category has no visible photographs to export.')
        return self.export_photos(output, paths, destination, cancel_event=cancel_event,
                                  progress_callback=progress_callback)

# END V1_5_1 FEATURES

# BEGIN PIC_SORT 1.6 FEATURES
class PicSortFeatures:
    """settings.json, album display names, the scan cache, new-people suggestions and people merging."""

    # Keys that describe this computer or this app copy; restoring a backup never replaces them.
    PORTABLE_KEYS = ('about', 'settings_version', 'data_folder', 'models_folder', 'extra_model_folders',
                     'preferences_imported')
    FACE_INDEX_RECIPE = 'yunet2023mar-sface2021dec-rgb1600-min32-thumb112-v1'
    MAX_INDEXED_FACES = 20000

    # ------------------------------------------------------------------ settings.json
    def _default_settings(self):
        return {
            'about': (f'{APP_NAME} settings. Close the app before editing this file. Folder paths may be '
                      'relative to this file\'s folder or use %VARIABLES% such as %USERPROFILE%. '
                      'Rename albums and people inside the app so folders and the database stay in step.'),
            'settings_version': 1,
            'data_folder': '',
            'models_folder': 'models',
            'extra_model_folders': [],
            'strict_offline': True,
            'new_people': {'enabled': True, 'min_photos': NEW_PEOPLE_MIN_PHOTOS, 'similarity': 0.45},
            'duplicates': {'find_similar_after_scan': True},
            'category_names': {},
            'people': {},
            'learning_albums': {},
        }

    def _settings_stamp(self):
        try:
            stat_result = self.settings_path.stat()
            return stat_result.st_mtime_ns, stat_result.st_size
        except OSError:
            return None

    def _load_settings_uncached(self):
        path = self.settings_path
        if not path.exists():
            data = self._default_settings()
            try:
                _atomic_json(path, data)
            except OSError as exc:
                self._runtime_notices.append(f'Could not create {path}: {exc}')
            return data
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict):
                raise ValueError('the file must contain one JSON object')
        except (OSError, ValueError) as exc:
            kept = path.with_name(path.stem + '.unreadable-' + time.strftime('%Y%m%d-%H%M%S') + path.suffix)
            try:
                shutil.copyfile(path, kept)
            except OSError:
                pass
            self._runtime_notices.append(f'{path.name} could not be read ({exc}). A copy was kept as {kept.name}; defaults are used.')
            data = self._default_settings()
            try:
                _atomic_json(path, data)
            except OSError:
                pass
            return data
        missing = {k: v for k, v in self._default_settings().items() if k not in data}
        if missing:
            data.update(missing)
            try:
                _atomic_json(path, data)
            except OSError:
                pass
        return data

    def _settings_data(self):
        """Parsed settings, cached until the file changes. Callers must not modify the result."""
        with self._settings_lock:
            stamp = self._settings_stamp()
            cache = getattr(self, '_settings_cache', None)
            if cache is not None and stamp is not None and cache[0] == stamp:
                return cache[1]
            data = self._load_settings_uncached()
            self._settings_cache = (self._settings_stamp(), data)
            return data

    def _read_settings_file(self):
        return copy.deepcopy(self._settings_data())

    def _write_settings_file(self, data):
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode('utf-8')) > 4 * 1048576:
            raise ValueError('Settings are too large.')
        with self._settings_lock:
            _atomic_json(self.settings_path, data)
            self._settings_cache = (self._settings_stamp(), json.loads(encoded))

    def _update_settings(self, mutate):
        with self._settings_lock:
            data = self._read_settings_file()
            mutate(data)
            self._write_settings_file(data)
            return copy.deepcopy(data)

    def _migrate_preferences_file(self, settings):
        """Bring preferences from an older data folder into settings.json once."""
        legacy = self.data_dir / 'preferences.json'
        if settings.get('preferences_imported') or not legacy.is_file():
            return settings
        try:
            old = json.loads(legacy.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            old = {}

        def mutate(data):
            if isinstance(old, dict):
                for key, value in old.items():
                    if key not in self.PORTABLE_KEYS and key not in data:
                        data[key] = value
            data['preferences_imported'] = True
        return self._update_settings(mutate)

    def _portable_path(self, value):
        """Store folders relative to the app folder or to %USERPROFILE% when possible."""
        if not isinstance(value, str) or not value.strip():
            return value
        candidate = Path(os.path.expandvars(value)).expanduser()
        if not candidate.is_absolute():
            return value
        candidate = candidate.resolve()
        try:
            relative = candidate.relative_to(self.app_dir.resolve())
            return relative.as_posix() or '.'
        except ValueError:
            pass
        try:
            relative = candidate.relative_to(Path.home().resolve())
            token = '%USERPROFILE%' if os.name == 'nt' else '~'
            return token + ('/' + relative.as_posix() if relative.parts else '')
        except ValueError:
            return str(candidate)

    def _replace_preferences(self, preferences):
        """Replace preference values (restore, import, relocation) but keep this computer's layout keys."""
        if not isinstance(preferences, dict):
            raise ValueError('Preferences must be an object.')

        def mutate(data):
            keep = {key: data[key] for key in self.PORTABLE_KEYS if key in data}
            data.clear()
            data.update({k: v for k, v in preferences.items() if k not in self.PORTABLE_KEYS})
            data.update(keep)
            for key, value in self._default_settings().items():
                data.setdefault(key, value)
            if isinstance(data.get('output_folder'), str):
                data['output_folder'] = self._portable_path(data['output_folder'])
        self._update_settings(mutate)

    def settings_summary(self):
        data = self._settings_data()
        people = data.get('new_people') if isinstance(data.get('new_people'), dict) else {}
        duplicates = data.get('duplicates') if isinstance(data.get('duplicates'), dict) else {}
        return dict(path=str(self.settings_path), data_dir=str(self.data_dir), models_dir=str(self.models_dir),
                    new_people=dict(enabled=bool(people.get('enabled', True)), min_photos=self._new_people_min_photos()),
                    find_similar_after_scan=bool(duplicates.get('find_similar_after_scan', True)))

    def update_feature_settings(self, values):
        """The few settings.json options the Settings page edits directly."""
        if not isinstance(values, dict):
            raise ValueError('Invalid settings.')

        def mutate(data):
            if 'new_people_enabled' in values or 'new_people_min_photos' in values:
                section = data.get('new_people') if isinstance(data.get('new_people'), dict) else {}
                if 'new_people_enabled' in values:
                    section['enabled'] = bool(values['new_people_enabled'])
                if 'new_people_min_photos' in values:
                    count = int(values['new_people_min_photos'])
                    if not 2 <= count <= 50:
                        raise ValueError('Choose between 2 and 50 photos.')
                    section['min_photos'] = count
                data['new_people'] = section
            if 'find_similar_after_scan' in values:
                section = data.get('duplicates') if isinstance(data.get('duplicates'), dict) else {}
                section['find_similar_after_scan'] = bool(values['find_similar_after_scan'])
                data['duplicates'] = section
        self._update_settings(mutate)
        self._new_people_cache = None
        return self.settings_summary()

    # ------------------------------------------------------------------ people names in settings.json
    def sync_people_settings(self):
        """Mirror people names into settings.json (written only when something changed)."""
        with self._connect() as db:
            current = {str(r[0]): str(r[1]) for r in db.execute('SELECT id,name FROM family_members ORDER BY created,id')}
        if self._settings_data().get('people') == current:
            return False
        self._update_settings(lambda data: data.__setitem__('people', current))
        return True

    def _apply_people_settings(self):
        """Names edited by hand in settings.json (while the app was closed) are applied on start."""
        wanted = self._settings_data().get('people')
        if not isinstance(wanted, dict):
            return
        with self._connect() as db:
            rows = dict(db.execute('SELECT id,name FROM family_members'))
            taken = {name.casefold(): mid for mid, name in rows.items()}
            for member_id, name in wanted.items():
                if member_id not in rows or not isinstance(name, str) or name == rows[member_id]:
                    continue
                try:
                    name = self._member_name(name)
                except ValueError:
                    continue
                if taken.get(name.casefold(), member_id) != member_id:
                    continue
                db.execute('UPDATE family_members SET name=? WHERE id=?', (name, member_id))
                taken.pop(rows[member_id].casefold(), None)
                taken[name.casefold()] = member_id

    # ------------------------------------------------------------------ album display names
    @staticmethod
    def _album_display_name(value):
        if not isinstance(value, str):
            raise ValueError('Enter an album name.')
        text = ' '.join(value.split())
        if not text or len(text) > 80 or any(ord(c) < 32 for c in text):
            raise ValueError('Enter an album name of 1–80 visible characters.')
        return text

    def _category_name_entries(self):
        """{category id: {'name': shown name, 'folder': folder on disk}} for renamed albums."""
        raw = self._settings_data().get('category_names', {})
        entries = {}
        if not isinstance(raw, dict):
            return entries
        for cid, value in raw.items():
            if not isinstance(cid, str):
                continue
            if isinstance(value, str):
                name, folder = value, None
            elif isinstance(value, dict):
                name, folder = value.get('name'), value.get('folder')
            else:
                continue
            try:
                name = self._album_display_name(name)
                folder = folder_display_name(folder if isinstance(folder, str) and folder.strip() else name)
            except ValueError:
                continue
            entries[cid] = dict(name=name, folder=folder)
        return entries

    def category_display(self, cid):
        entry = self._category_name_entries().get(cid)
        return entry['name'] if entry else str(cid).replace('_', ' ')

    def category_folder(self, cid):
        """The folder on disk for a category id. Others, Family and clusters keep their names."""
        entry = self._category_name_entries().get(cid)
        return entry['folder'] if entry else cid

    def category_names(self):
        return {cid: entry['name'] for cid, entry in self._category_name_entries().items()}

    def _folder_owner(self, folder):
        """The category id stored in this folder, or None."""
        key = str(folder).casefold()
        entries = self._category_name_entries()
        for cid, entry in entries.items():
            if entry['folder'].casefold() == key:
                return cid
        for cid in self.categories:
            if cid not in entries and cid.casefold() == key:
                return cid
        return None

    def _check_album_name_free(self, output, cid, display, folder, current_folder=None, check_disk=True):
        """Refuse a shown name or folder that already belongs to another album."""
        for other in set(self.categories) | set(self._category_name_entries()):
            if other != cid and self.category_display(other).casefold() == display.casefold():
                raise ValueError(f'An album called "{display}" already exists. Use Merge to combine the two albums.')
        owner = self._folder_owner(folder)
        if owner is not None and owner != cid:
            raise ValueError(f'The folder "{folder}" already belongs to the album "{self.category_display(owner)}".')
        if check_disk and output.is_dir() and self._name_key(folder) != self._name_key(current_folder or ''):
            for entry in output.iterdir():
                if self._name_key(entry.name) == self._name_key(folder):
                    raise ValueError(f'A folder called "{entry.name}" already exists in this library. '
                                     'Choose another name, or move that folder out first.')

    def _category_change_label(self, plan):
        operation, source, target = plan['operation'], plan['name'], plan['target']
        shown = self.category_display(source) if source else ''
        after = (plan.get('names_after') or {}).get(source)
        if operation == 'rename':
            return f'Rename album "{shown}" to "{after["name"] if after else source.replace("_", " ")}"'
        if operation == 'merge':
            return f'Merge album "{shown}" into "{self.category_display(target)}"'
        if operation == 'create':
            return f'Create album "{after["name"] if after else shown}"'
        base = {'edit': 'Edit album description', 'delete': 'Delete album',
                'reset_defaults': 'Restore missing default albums'}[operation]
        return base + (f': {shown}' if shown else '')

    def _set_category_name_entries(self, changes):
        current = self._category_name_entries()
        changes = {cid: value for cid, value in (changes or {}).items() if current.get(cid) != value}
        if not changes:
            return

        def mutate(data):
            names = data.get('category_names')
            names = dict(names) if isinstance(names, dict) else {}
            for cid, value in changes.items():
                if value is None:
                    names.pop(cid, None)
                else:
                    names[cid] = dict(name=value['name'], folder=value['folder'])
            data['category_names'] = names
        self._update_settings(mutate)

    @staticmethod
    def _folder_images(output_folder, folder):
        directory = ImageSorterEngine._subdirectory(output_folder, [folder])
        if not directory.is_dir():
            return []
        return [str(p) for p in sorted(directory.iterdir(), key=lambda p: p.name.lower())
                if p.is_file() and not p.is_symlink() and p.suffix.lower() in VALID_EXTENSIONS]

    # ------------------------------------------------------------------ database
    def _initialize_pic_sort_database(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS scan_hash_cache (
                path_key TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
                ctime_ns INTEGER NOT NULL, file_hash TEXT NOT NULL, checked REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS face_index_files (
                file_hash TEXT NOT NULL, recipe TEXT NOT NULL, face_count INTEGER NOT NULL,
                checked REAL NOT NULL, PRIMARY KEY(file_hash,recipe));
            CREATE TABLE IF NOT EXISTS face_index (
                file_hash TEXT NOT NULL, recipe TEXT NOT NULL, face_idx INTEGER NOT NULL,
                feature BLOB NOT NULL, thumbnail TEXT NOT NULL, score REAL NOT NULL, box TEXT NOT NULL,
                PRIMARY KEY(file_hash,recipe,face_idx));
            CREATE TABLE IF NOT EXISTS new_people_dismissed (
                id TEXT PRIMARY KEY, feature BLOB NOT NULL, created REAL NOT NULL);
        ''')

    # ------------------------------------------------------------------ skip unchanged files
    def _scan_hash(self, db, path, event=None):
        """SHA-256 of a file, reused while its size and timestamps are unchanged. Returns (hash, reused)."""
        p = Path(path)
        stamp = self._fingerprint(p)
        key = os.path.normcase(str(p.absolute()))
        row = db.execute('SELECT size,mtime_ns,ctime_ns,file_hash FROM scan_hash_cache WHERE path_key=?', (key,)).fetchone()
        if row is not None and tuple(row[:3]) == tuple(stamp):
            return row[3], True
        digest = self.get_file_hash(p, event)
        if self._fingerprint(p) != stamp:
            raise OSError('The file changed while it was being read; scan it again.')
        db.execute('INSERT OR REPLACE INTO scan_hash_cache VALUES(?,?,?,?,?,?)', (key, *stamp, digest, time.time()))
        return digest, False

    # ------------------------------------------------------------------ face index for new-people suggestions
    def _store_face_index(self, db, digest, faces):
        recipe = self.FACE_INDEX_RECIPE
        db.execute('DELETE FROM face_index WHERE file_hash=? AND recipe=?', (digest, recipe))
        for face in faces:
            thumbnail = face.get('thumbnail') or ''
            if not thumbnail.startswith('data:image/jpeg;base64,'):
                continue
            feature = self._validate_face_feature(face['feature']).astype('<f4').tobytes()
            db.execute('INSERT OR REPLACE INTO face_index VALUES(?,?,?,?,?,?,?)',
                       (digest, recipe, int(face['index']), feature, thumbnail,
                        float(face.get('detection_score', 0)), json.dumps(face.get('bbox', []))))
        db.execute('INSERT OR REPLACE INTO face_index_files VALUES(?,?,?,?)', (digest, recipe, len(faces), time.time()))
        self._save_face_presence(db, digest, len(faces))
        self._new_people_cache = None

    def _new_people_settings(self):
        section = self._settings_data().get('new_people')
        return section if isinstance(section, dict) else {}

    def _new_people_min_photos(self):
        try:
            return max(2, min(50, int(self._new_people_settings().get('min_photos', NEW_PEOPLE_MIN_PHOTOS))))
        except (TypeError, ValueError):
            return NEW_PEOPLE_MIN_PHOTOS

    def new_people_enabled(self):
        return bool(self._new_people_settings().get('enabled', True))

    def index_library_faces(self, output_folder, cancel_event=None, progress_callback=None):
        """Find faces in organized photos once, so people who appear repeatedly can be suggested."""
        output = self.validate_paths([], output_folder)
        report = dict(face_photos_indexed=0, face_index_pending=0, face_index_errors=[], cancelled=False)
        with self._exclusive(), self._connect() as db:
            recipe = self.FACE_INDEX_RECIPE
            done = {r[0] for r in db.execute('SELECT file_hash FROM face_index_files WHERE recipe=?', (recipe,))}
            pending = list({r['file_hash']: r for r in self._visible_records(db, output)
                            if r['file_hash'] not in done}.values())
            report['face_index_pending'] = len(pending)
            if not pending:
                return report
            try:
                self._ensure_face_models(cancel_event)
                for index, row in enumerate(pending):
                    _cancelled(cancel_event)
                    try:
                        stamp = self._fingerprint(row['path'])
                        if self._scan_hash(db, row['path'], cancel_event)[0] != row['file_hash']:
                            raise OSError('The photo changed. Refresh the library and try again.')
                        faces = self._extract_faces(row['path'], cancel_event, include_thumbnails=True)
                        if self._fingerprint(row['path']) != stamp:
                            raise OSError('The photo changed while faces were being found.')
                        self._store_face_index(db, row['file_hash'], faces)
                        db.commit()
                        report['face_photos_indexed'] += 1
                    except ScanCancelled:
                        raise
                    except Exception as exc:
                        report['face_index_errors'].append(dict(path=row['path'], stage='people suggestions', error=str(exc)))
                    if progress_callback:
                        progress_callback(index + 1, len(pending), 'Looking for people who appear in several photos')
            except ScanCancelled:
                report['cancelled'] = True
            report['face_index_pending'] = max(0, len(pending) - report['face_photos_indexed'] - len(report['face_index_errors']))
        return report

    def _reference_matrix(self, db):
        rows = []
        for (blob,) in db.execute('SELECT feature FROM family_references'):
            try:
                rows.append(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')))
            except (ValueError, TypeError):
                continue
        return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 128), dtype=np.float32)

    def new_people_suggestions(self, output_folder, limit=6):
        """People (unknown faces) who appear in at least min_photos different organized photos."""
        if not self.new_people_enabled():
            return []
        output = Path(output_folder).expanduser().resolve()
        recipe = self.FACE_INDEX_RECIPE
        settings = self._new_people_settings()
        try:
            similarity = max(.30, min(.80, float(settings.get('similarity', .45))))
        except (TypeError, ValueError):
            similarity = .45
        min_photos = self._new_people_min_photos()
        with self._connect() as db:
            records = self._visible_records(db, output)
            paths = {}
            for row in records:
                paths.setdefault(row['file_hash'], row['path'])
            signature_rows = [db.execute('SELECT COUNT(*),MAX(rowid) FROM face_index WHERE recipe=?', (recipe,)).fetchone(),
                              db.execute('SELECT COUNT(*),MAX(rowid) FROM family_references').fetchone(),
                              db.execute('SELECT COUNT(*) FROM new_people_dismissed').fetchone()]
            signature = hashlib.sha256(json.dumps([signature_rows, sorted(paths), similarity, min_photos, limit],
                                                  default=str).encode()).hexdigest()
            cache = getattr(self, '_new_people_cache', None)
            if cache and cache[0] == signature:
                return copy.deepcopy(cache[1])
            references = self._reference_matrix(db)
            dismissed = []
            for (blob,) in db.execute('SELECT feature FROM new_people_dismissed'):
                try:
                    dismissed.append(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')))
                except (ValueError, TypeError):
                    continue
            faces = []
            for digest, index, blob, score in db.execute(
                    'SELECT file_hash,face_idx,feature,score FROM face_index WHERE recipe=? ORDER BY score DESC', (recipe,)):
                if digest not in paths:
                    continue
                try:
                    faces.append((digest, int(index), self._validate_face_feature(np.frombuffer(blob, dtype='<f4')), float(score)))
                except (ValueError, TypeError):
                    continue
                if len(faces) >= self.MAX_INDEXED_FACES:
                    break
        result = []
        if faces:
            matrix = np.stack([f for _, _, f, _ in faces]).astype(np.float32)
            # Faces that already look like someone in People are not suggested again.
            known = (matrix @ references.T).max(axis=1) >= .40 if len(references) else np.zeros(len(faces), bool)
            centroids = np.zeros_like(matrix)
            sums = np.zeros_like(matrix)
            groups = []
            for i in np.where(~known)[0]:
                vector = matrix[i]
                if groups:
                    sims = centroids[:len(groups)] @ vector
                    best = int(np.argmax(sims))
                    if float(sims[best]) >= similarity:
                        groups[best].append(int(i))
                        sums[best] += vector
                        centroids[best] = sums[best] / max(float(np.linalg.norm(sums[best])), 1e-8)
                        continue
                sums[len(groups)] = vector
                centroids[len(groups)] = vector
                groups.append([int(i)])
            dismissed_matrix = np.asarray(dismissed, dtype=np.float32) if dismissed else None
            for g, members in enumerate(groups):
                photos = {}
                for i in members:
                    digest = faces[i][0]
                    if digest not in photos or faces[i][3] > faces[photos[digest]][3]:
                        photos[digest] = i
                if len(photos) < min_photos:
                    continue
                centre = centroids[g]
                if dismissed_matrix is not None and float((dismissed_matrix @ centre).max()) >= similarity + .05:
                    continue
                chosen = sorted(photos.values(), key=lambda i: -faces[i][3])
                keys = [[faces[i][0], faces[i][1]] for i in chosen]
                ident = hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()[:16]
                result.append(dict(id=ident, count=len(photos), face_keys=keys,
                                   paths=[paths[d] for d, _ in keys]))
            result.sort(key=lambda row: (-row['count'], row['id']))
            result = result[:max(1, int(limit))]
            if result:
                with self._connect() as db:
                    for row in result:
                        thumbs = []
                        for digest, index in row['face_keys'][:6]:
                            found = db.execute('SELECT thumbnail FROM face_index WHERE recipe=? AND file_hash=? AND face_idx=?',
                                               (recipe, digest, index)).fetchone()
                            if found:
                                thumbs.append(found[0])
                        row['thumbnails'] = thumbs
        self._new_people_cache = (signature, copy.deepcopy(result))
        return result

    def _suggested_faces(self, db, face_keys):
        recipe = self.FACE_INDEX_RECIPE
        best = {}
        for item in face_keys or []:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('This suggestion changed. Refresh and try again.')
            digest, index = str(item[0]), int(item[1])
            row = db.execute('SELECT file_hash,face_idx,feature,thumbnail,score FROM face_index '
                             'WHERE recipe=? AND file_hash=? AND face_idx=?', (recipe, digest, index)).fetchone()
            if row is not None and (digest not in best or row[4] > best[digest][4]):
                best[digest] = row
        return sorted(best.values(), key=lambda r: -r[4])

    def add_suggested_person(self, output_folder, face_keys, name, threshold=FACE_THRESHOLD):
        """Create a person from a suggestion and tag the photos it was found in (undoable)."""
        output = self.validate_paths([], output_folder)
        name = self._member_name(name)
        with self._connect() as db:
            rows = self._suggested_faces(db, face_keys)
        if len(rows) < MIN_FAMILY_REFERENCES:
            raise ValueError('This person needs to appear in at least 2 photos. Refresh and try again.')
        references = [dict(file_hash=r[0], feature=np.frombuffer(r[2], dtype='<f4'), thumbnail=r[3],
                           face_index=int(r[1]), source_name=f'Suggested by {APP_NAME}')
                      for r in rows[:MAX_FAMILY_REFERENCES]]
        member_id = self.save_family_member(name, references)
        tagged = 0
        with self._exclusive(), self._connect() as db:
            key = self._output_key(output)
            centre = np.mean([self._validate_face_feature(np.frombuffer(r[2], dtype='<f4')) for r in rows], axis=0)
            centre /= max(float(np.linalg.norm(centre)), 1e-8)
            for digest, _index, blob, _thumb, _score in rows:
                if self._manual_people(db, output, digest) is not None:
                    continue  # the person's own corrections always win
                score = float(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')) @ centre)
                db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)', (key, digest, member_id, round(score, 6)))
                tagged += 1
            self._record_action(db, output, 'new_person', dict(member_id=member_id, name=name,
                                label=f'Add {name} to People'))
        self._new_people_cache = None
        self.sync_people_settings()
        return dict(member_id=member_id, tagged=tagged, references=len(references))

    def add_suggestion_to_person(self, output_folder, face_keys, member_id):
        """The suggested face belongs to someone already in People: add these photos to them (undoable)."""
        output = self.validate_paths([], output_folder)
        member_id = str(member_id)
        with self._exclusive(), self._connect() as db:
            found = db.execute('SELECT name FROM family_members WHERE id=?', (member_id,)).fetchone()
            if found is None:
                raise ValueError('This person is no longer in People. Refresh and try again.')
            name = found[0]
            rows = self._suggested_faces(db, face_keys)
            if not rows:
                raise ValueError('This suggestion changed. Refresh and try again.')
            existing = {r[0] for r in db.execute('SELECT file_hash FROM family_references WHERE member_id=?', (member_id,))}
            room = max(0, MAX_FAMILY_REFERENCES - len(existing))
            added = []
            for digest, index, blob, thumbnail, _score in rows:
                if room <= 0:
                    break
                if digest in existing:
                    continue
                reference_id = uuid.uuid4().hex
                db.execute('INSERT INTO family_references VALUES(?,?,?,?,?,?,?)',
                           (reference_id, member_id, digest, blob, thumbnail, int(index), f'Suggested by {APP_NAME}'))
                added.append(reference_id)
                existing.add(digest)
                room -= 1
            key = self._output_key(output)
            centre = np.mean([self._validate_face_feature(np.frombuffer(r[2], dtype='<f4')) for r in rows], axis=0)
            centre /= max(float(np.linalg.norm(centre)), 1e-8)
            previous, tagged = [], 0
            for digest, _index, blob, _thumbnail, _score in rows:
                if self._manual_people(db, output, digest) is not None:
                    continue  # the person's own corrections always win
                old = db.execute('SELECT score FROM family_matches WHERE output_root=? AND file_hash=? AND member_id=?',
                                 (key, digest, member_id)).fetchone()
                previous.append([digest, None if old is None else float(old[0])])
                score = float(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')) @ centre)
                db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)',
                           (key, digest, member_id, round(max(score, float(old[0]) if old else -1.0), 6)))
                tagged += 1
            db.execute('DELETE FROM family_checks')
            self._record_action(db, output, 'person_faces', dict(
                member_id=member_id, references=added, matches=previous,
                label=f'Add {len(rows)} photo{"s" if len(rows) != 1 else ""} to {name}'))
        self._new_people_cache = None
        return dict(member_id=member_id, tagged=tagged, references=len(added), name=name)

    def _undo_person_faces(self, db, output, payload):
        member_id = str(payload.get('member_id', ''))
        for reference_id in payload.get('references', []):
            db.execute('DELETE FROM family_references WHERE id=? AND member_id=?', (str(reference_id), member_id))
        key = self._output_key(output)
        for digest, old in payload.get('matches', []):
            if old is None:
                db.execute('DELETE FROM family_matches WHERE output_root=? AND file_hash=? AND member_id=?',
                           (key, digest, member_id))
            else:
                db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)', (key, digest, member_id, float(old)))
        db.execute('DELETE FROM family_checks')
        self._new_people_cache = None
        return dict(errors=[])

    def dismiss_suggested_person(self, face_keys):
        with self._exclusive(), self._connect() as db:
            rows = self._suggested_faces(db, face_keys)
            if not rows:
                raise ValueError('This suggestion changed. Refresh and try again.')
            centre = np.mean([self._validate_face_feature(np.frombuffer(r[2], dtype='<f4')) for r in rows], axis=0)
            centre = (centre / max(float(np.linalg.norm(centre)), 1e-8)).astype('<f4')
            db.execute('INSERT OR REPLACE INTO new_people_dismissed VALUES(?,?,?)', (uuid.uuid4().hex, centre.tobytes(), time.time()))
        self._new_people_cache = None
        return True

    def reset_dismissed_people(self):
        with self._exclusive(), self._connect() as db:
            count = db.execute('SELECT COUNT(*) FROM new_people_dismissed').fetchone()[0]
            db.execute('DELETE FROM new_people_dismissed')
        self._new_people_cache = None
        return count

    def _undo_new_person(self, db, output, payload):
        member_id = str(payload.get('member_id', ''))
        if not db.execute('SELECT 1 FROM family_members WHERE id=?', (member_id,)).fetchone():
            return dict(errors=[])  # already removed
        db.execute('DELETE FROM family_references WHERE member_id=?', (member_id,))
        db.execute('DELETE FROM family_matches WHERE member_id=?', (member_id,))
        db.execute('DELETE FROM family_members WHERE id=?', (member_id,))
        for root, digest, members in db.execute('SELECT output_root,file_hash,members FROM photo_people_overrides').fetchall():
            try:
                values = json.loads(members)
            except ValueError:
                continue
            if isinstance(values, list) and member_id in values:
                db.execute('UPDATE photo_people_overrides SET members=? WHERE output_root=? AND file_hash=?',
                           (json.dumps([v for v in values if v != member_id]), root, digest))
        db.execute('DELETE FROM family_checks')
        self._new_people_cache = None
        return dict(errors=[])

    # ------------------------------------------------------------------ merge people
    def merge_family_members(self, output_folder, source_id, target_id):
        """Combine two people: references, automatic tags and manual tags move to the target."""
        output = self.validate_paths([], output_folder)
        source_id, target_id = str(source_id), str(target_id)
        if source_id == target_id:
            raise ValueError('Choose two different people to merge.')
        with self._exclusive(), self._connect() as db:
            names = dict(db.execute('SELECT id,name FROM family_members'))
            if source_id not in names or target_id not in names:
                raise ValueError('One of these people no longer exists. Refresh and try again.')
            encode = lambda blob: base64.b64encode(blob).decode('ascii')
            snapshot = dict(
                member=list(db.execute('SELECT id,name,created FROM family_members WHERE id=?', (source_id,)).fetchone()),
                references=[[r[0], r[1], r[2], encode(r[3]), r[4], r[5], r[6]] for r in db.execute(
                    'SELECT id,member_id,file_hash,feature,thumbnail,face_index,source_name FROM family_references '
                    'WHERE member_id IN (?,?) ORDER BY rowid', (source_id, target_id))],
                matches=[list(r) for r in db.execute('SELECT output_root,file_hash,member_id,score FROM family_matches '
                                                     'WHERE member_id IN (?,?)', (source_id, target_id))],
                overrides=[])
            for row in db.execute('SELECT output_root,file_hash,members,updated FROM photo_people_overrides').fetchall():
                try:
                    values = json.loads(row[2])
                except ValueError:
                    continue
                if isinstance(values, list) and source_id in values:
                    snapshot['overrides'].append(list(row))
                    merged = list(dict.fromkeys(target_id if v == source_id else v for v in values))
                    db.execute('UPDATE photo_people_overrides SET members=? WHERE output_root=? AND file_hash=?',
                               (json.dumps(merged), row[0], row[1]))
            target_hashes = {r[0] for r in db.execute('SELECT file_hash FROM family_references WHERE member_id=?', (target_id,))}
            for ref_id, digest in db.execute('SELECT id,file_hash FROM family_references WHERE member_id=? ORDER BY rowid',
                                             (source_id,)).fetchall():
                if digest in target_hashes or len(target_hashes) >= MAX_FAMILY_REFERENCES:
                    db.execute('DELETE FROM family_references WHERE id=?', (ref_id,))
                else:
                    db.execute('UPDATE family_references SET member_id=? WHERE id=?', (target_id, ref_id))
                    target_hashes.add(digest)
            for root, digest, score in db.execute('SELECT output_root,file_hash,score FROM family_matches WHERE member_id=?',
                                                  (source_id,)).fetchall():
                existing = db.execute('SELECT score FROM family_matches WHERE output_root=? AND file_hash=? AND member_id=?',
                                      (root, digest, target_id)).fetchone()
                db.execute('DELETE FROM family_matches WHERE output_root=? AND file_hash=? AND member_id=?', (root, digest, source_id))
                db.execute('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)',
                           (root, digest, target_id, max(float(score), float(existing[0]) if existing else -1.0)))
            db.execute('DELETE FROM family_members WHERE id=?', (source_id,))
            db.execute('DELETE FROM family_checks')
            after = sorted(r[0] for r in db.execute('SELECT id FROM family_references WHERE member_id=?', (target_id,)))
            self._record_action(db, output, 'people_merge', dict(
                source_id=source_id, target_id=target_id, snapshot=snapshot, after_references=after,
                label=f'Merge {names[source_id]} into {names[target_id]}'))
        self._new_people_cache = None
        self.sync_people_settings()
        return dict(merged=True, target_id=target_id, references=len(after))

    def _undo_people_merge(self, db, output, payload):
        source_id, target_id = payload['source_id'], payload['target_id']
        snapshot = payload['snapshot']
        if db.execute('SELECT 1 FROM family_members WHERE id=?', (source_id,)).fetchone():
            raise ValueError('That person already exists again; Undo was not needed.')
        if not db.execute('SELECT 1 FROM family_members WHERE id=?', (target_id,)).fetchone():
            raise ValueError('The merged person was removed afterwards, so this merge cannot be undone.')
        current = sorted(r[0] for r in db.execute('SELECT id FROM family_references WHERE member_id=?', (target_id,)))
        if current != sorted(payload.get('after_references', [])):
            raise ValueError('References for this person changed after the merge. Undo those changes first.')
        db.execute('INSERT INTO family_members VALUES(?,?,?)', tuple(snapshot['member']))
        db.execute('DELETE FROM family_references WHERE member_id IN (?,?)', (source_id, target_id))
        for ref_id, member_id, digest, feature, thumb, index, source_name in snapshot['references']:
            db.execute('INSERT OR REPLACE INTO family_references VALUES(?,?,?,?,?,?,?)',
                       (ref_id, member_id, digest, base64.b64decode(feature), thumb, index, source_name))
        db.execute('DELETE FROM family_matches WHERE member_id IN (?,?)', (source_id, target_id))
        db.executemany('INSERT OR REPLACE INTO family_matches VALUES(?,?,?,?)', [tuple(r) for r in snapshot['matches']])
        for root, digest, members, updated in snapshot['overrides']:
            db.execute('INSERT OR REPLACE INTO photo_people_overrides VALUES(?,?,?,?)', (root, digest, members, updated))
        db.execute('DELETE FROM family_checks')
        self._new_people_cache = None
        return dict(errors=[])

# END PIC_SORT 1.6 FEATURES


# BEGIN V1_6 LEARNING ALBUMS
LEARNING_MIN_EXAMPLES = 5
LEARNING_FACE_MATCH = 0.45
LEARNING_MAX_REVIEW = 200


class LearningAlbumFeatures:
    """Albums that learn from the photos you put in them.

    No model is trained or changed. An album remembers the fingerprints of the photos you chose
    for it: the OpenCLIP image fingerprint and the SFace fingerprints of the faces in it. A new
    photo is compared with those examples (nearest examples, the people who keep appearing in
    them, and the day they were taken). A tiny per-album scorer, a scikit-learn logistic
    regression on the frozen OpenCLIP fingerprints, is fitted in milliseconds.

    Only your choices teach an album: photos you moved or dropped into it, photos you accepted,
    and photos you rejected (as "not this"). Photos the app placed by itself are not examples
    until you accept them, so one wrong guess cannot pull in more wrong guesses.
    """

    # ------------------------------------------------------------------ storage
    def _initialize_learning_database(self, db):
        db.executescript('''
            CREATE TABLE IF NOT EXISTS album_auto (
                output_root TEXT NOT NULL, file_hash TEXT NOT NULL, category TEXT NOT NULL,
                score REAL NOT NULL, reasons TEXT NOT NULL, previous_rel TEXT NOT NULL,
                created REAL NOT NULL, PRIMARY KEY(output_root,file_hash));
            CREATE TABLE IF NOT EXISTS album_ignored_faces (
                category TEXT NOT NULL, id TEXT NOT NULL, feature BLOB NOT NULL,
                thumbnail TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(category,id));
        ''')

    # ------------------------------------------------------------------ per-album options (settings.json)
    def _learning_section(self):
        raw = self._settings_data().get('learning_albums')
        return raw if isinstance(raw, dict) else {}

    def album_learning_options(self, cid):
        raw = self._learning_section().get(cid)
        raw = raw if isinstance(raw, dict) else {}
        try:
            strictness = int(raw.get('strictness', 50))
        except (TypeError, ValueError):
            strictness = 50
        return dict(enabled=raw.get('enabled', True) is not False,
                    strictness=max(0, min(100, strictness)),
                    ignore_look=raw.get('ignore_look') is True,
                    text_matching=raw.get('text_matching', True) is not False)

    def _write_learning_options(self, changes):
        """changes: {album id: options to merge, or None to forget the album}."""
        def mutate(data):
            section = data.get('learning_albums')
            section = dict(section) if isinstance(section, dict) else {}
            for cid, value in changes.items():
                if value is None:
                    section.pop(cid, None)
                else:
                    current = section.get(cid)
                    current = dict(current) if isinstance(current, dict) else {}
                    current.update(value)
                    section[cid] = current
            for cid in list(section):
                if cid not in self.categories:
                    section.pop(cid, None)
            data['learning_albums'] = section
        self._update_settings(mutate)
        self._learning_cache = None

    def set_album_learning_options(self, cid, values):
        if cid not in self.categories:
            raise ValueError('This album is no longer available.')
        if not isinstance(values, dict):
            raise ValueError('Invalid album options.')
        clean = {}
        for key in ('enabled', 'ignore_look', 'text_matching'):
            if key in values:
                if type(values[key]) is not bool:
                    raise ValueError('This option must be on or off.')
                clean[key] = values[key]
        if 'strictness' in values:
            value = values['strictness']
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
                raise ValueError('Strictness must be between 0 and 100.')
            clean['strictness'] = int(round(value))
        if clean:
            self._write_learning_options({cid: clean})
        return self.album_learning_options(cid)

    def _text_sorted_names(self, names, text_matrix):
        """Albums that also sort by their name/description. Albums made from photos sort only by learning."""
        keep = [i for i, name in enumerate(names) if self.album_learning_options(name)['text_matching']]
        if len(keep) == len(names):
            return names, text_matrix
        matrix = np.asarray(text_matrix)
        return [names[i] for i in keep], (matrix[keep] if keep else matrix[:0])

    # ------------------------------------------------------------------ reading a library
    @staticmethod
    def _learning_chunks(values, size=400):
        values = list(values)
        for start in range(0, len(values), size):
            yield values[start:start + size]

    def _learning_locations(self, db, output):
        """{hash: [location]}. kind is album (directly in an album folder), others, or user
        (a folder you made yourself, a sub-folder, or the old Family folder)."""
        located, by_path, owners = {}, {}, {}
        for row in self._visible_records(db, output):
            parts = Path(row['relative']).parts
            folder = parts[0]
            if folder == 'Others':
                kind, cid = 'others', None
            else:
                if folder not in owners:
                    owners[folder] = self._folder_owner(folder)
                cid = owners[folder]
                kind = 'album' if cid and len(parts) == 2 else 'user'
            located.setdefault(row['file_hash'], []).append(
                dict(kind=kind, cid=cid, folder=folder, path=row['path'], relative=row['relative']))
            by_path[os.path.normcase(str(Path(row['path']).resolve()))] = row['file_hash']
        return located, by_path

    def _learning_labels(self, db):
        labels = {}
        for digest, category, label in db.execute(
                'SELECT file_hash,category,label FROM category_examples WHERE model_key=?', (self.model_key,)):
            labels.setdefault(digest, {})[category] = int(label)
        return labels

    def _learning_auto_rows(self, db, output):
        rows = {}
        for digest, category, score, reasons, previous, created in db.execute(
                'SELECT file_hash,category,score,reasons,previous_rel,created FROM album_auto WHERE output_root=?',
                (self._output_key(output),)):
            try:
                reasons = json.loads(reasons)
            except ValueError:
                reasons = []
            rows[digest] = dict(category=category, score=float(score), previous_rel=previous, created=float(created),
                                reasons=[str(r) for r in reasons] if isinstance(reasons, list) else [])
        return rows

    def _learning_embeddings(self, db, hashes):
        result = {}
        for chunk in self._learning_chunks(hashes):
            marks = ','.join('?' * len(chunk))
            for digest, dimension, blob in db.execute(
                    f'SELECT file_hash,dimension,vector FROM embeddings WHERE model_key=? AND file_hash IN ({marks})',
                    (self.model_key, *chunk)):
                try:
                    vector = np.frombuffer(blob, dtype='<f4').astype(np.float32)
                    norm = float(np.linalg.norm(vector))
                    if vector.size == dimension and np.isfinite(vector).all() and norm > 1e-8:
                        result[digest] = vector / norm
                except (TypeError, ValueError):
                    continue
        return result

    def _learning_faces(self, db, hashes):
        """{hash: (face numbers, matrix k×128)} for photos whose faces were looked at (k may be 0)."""
        recipe, found = self.FACE_INDEX_RECIPE, {}
        for chunk in self._learning_chunks(hashes):
            marks = ','.join('?' * len(chunk))
            for (digest,) in db.execute(f'SELECT file_hash FROM face_index_files WHERE recipe=? AND file_hash IN ({marks})',
                                        (recipe, *chunk)):
                found.setdefault(digest, [])
            for digest, index, blob in db.execute(
                    f'SELECT file_hash,face_idx,feature FROM face_index WHERE recipe=? AND file_hash IN ({marks})',
                    (recipe, *chunk)):
                try:
                    found.setdefault(digest, []).append((int(index), self._validate_face_feature(np.frombuffer(blob, dtype='<f4'))))
                except (TypeError, ValueError):
                    continue
        result = {}
        for digest, rows in found.items():
            rows.sort(key=lambda row: row[0])
            result[digest] = ([i for i, _ in rows],
                              np.stack([v for _, v in rows]).astype(np.float32) if rows else np.empty((0, 128), np.float32))
        return result

    def _learning_dates(self, db, hashes):
        import datetime
        result = {}
        for chunk in self._learning_chunks(hashes):
            marks = ','.join('?' * len(chunk))
            for digest, taken, source in db.execute(
                    f'SELECT file_hash,taken_at,date_source FROM media_info WHERE file_hash IN ({marks})', chunk):
                if source != 'exif':
                    continue  # a copy's file date says when it was copied, not when it was taken
                try:
                    result[digest] = datetime.date.fromisoformat(str(taken)[:10]).toordinal()
                except ValueError:
                    continue
        return result

    def _learning_references(self, db):
        """People in People, for naming the faces an album keeps seeing."""
        names = dict(db.execute('SELECT id,name FROM family_members'))
        vectors = {}
        for member_id, blob in db.execute('SELECT member_id,feature FROM family_references'):
            try:
                vectors.setdefault(member_id, []).append(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')))
            except (TypeError, ValueError):
                continue
        return [(member_id, names[member_id], np.stack(rows)) for member_id, rows in vectors.items() if member_id in names]

    def _learning_ignored(self, db, cid):
        rows = []
        for pid, blob, thumbnail in db.execute('SELECT id,feature,thumbnail FROM album_ignored_faces WHERE category=? '
                                               'ORDER BY created', (cid,)):
            try:
                rows.append((pid, self._validate_face_feature(np.frombuffer(blob, dtype='<f4')), thumbnail))
            except (TypeError, ValueError):
                continue
        return rows

    def _cached_concept_matrix(self, db):
        """The concept vocabulary's text fingerprints, only if already computed (never loads a model)."""
        prompts = [p for label, hint in SEMANTIC_CONCEPTS for p in
                   (f'a photo of {label.lower()}', f'a photograph showing {hint}')]
        identity = hashlib.sha256((self.model_key + '|concept-v1|' + '\n'.join(prompts)).encode()).hexdigest()
        names = [label for label, _ in SEMANTIC_CONCEPTS]
        if self._concept_cache is not None and self._concept_cache[0] == identity:
            return names, self._concept_cache[1]
        row = db.execute('SELECT rows,dimension,vector FROM semantic_vectors WHERE cache_key=?', (identity,)).fetchone()
        if not row:
            return names, None
        try:
            rows, dim, blob = row
            matrix = np.frombuffer(blob, dtype='<f4').reshape(rows, dim).copy()
            if rows != len(names) or not np.isfinite(matrix).all():
                return names, None
            return names, matrix
        except (TypeError, ValueError):
            return names, None

    # ------------------------------------------------------------------ the album models
    @staticmethod
    def _learning_thresholds(strictness):
        """(sure, maybe) confidence cut-offs. 0 = only sure matches, 100 = catch more."""
        t = max(0, min(100, int(strictness))) / 100.0
        return 0.88 - 0.16 * t, 0.62 - 0.20 * t

    @staticmethod
    def _spread(values, limit):
        """A stable, evenly spread sample (no randomness, so results do not jump around)."""
        values = sorted(values)
        if len(values) <= limit:
            return values
        step = len(values) / float(limit)
        return [values[int(i * step)] for i in range(limit)]

    def _fit_album(self, album, emb, faces, dates, other_examples, background, references, ignored):
        examples = [d for d in album['examples'] if d in emb]
        album['examples_ready'] = len(examples)
        if len(examples) < LEARNING_MIN_EXAMPLES:
            return None
        matrix = np.stack([emb[d] for d in examples]).astype(np.float32)

        # People: faces that keep appearing in the example photos.
        face_rows, indexed = [], 0
        for digest in examples:
            if digest in faces:
                indexed += 1
                numbers, vectors = faces[digest]
                face_rows.extend((digest, n, v) for n, v in zip(numbers, vectors))
        groups = []
        for digest, number, vector in face_rows:
            best, best_sim = None, -1.0
            for group in groups:
                similarity = float(group['centroid'] @ vector)
                if similarity > best_sim:
                    best, best_sim = group, similarity
            if best is not None and best_sim >= LEARNING_FACE_MATCH:
                best['members'].append((digest, number, vector))
                best['sum'] = best['sum'] + vector
                best['centroid'] = best['sum'] / max(float(np.linalg.norm(best['sum'])), 1e-8)
            else:
                groups.append(dict(members=[(digest, number, vector)], sum=vector.copy(), centroid=vector.copy()))
        min_photos = max(2, int(round(0.1 * indexed)))
        people, ignored_people = [], []
        ignored_matrix = np.stack([v for _, v, _ in ignored]) if ignored else None
        for group in groups:
            photos = {d for d, _, _ in group['members']}
            if len(photos) < min_photos:
                continue
            keys = sorted(f'{d}:{n}' for d, n, _ in group['members'])
            pid = hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:12]
            if ignored_matrix is not None and float((ignored_matrix @ group['centroid']).max()) >= LEARNING_FACE_MATCH:
                ignored_people.append(pid)
                continue
            member_id, name = None, None
            for ref_id, ref_name, ref_vectors in references:
                if float((ref_vectors @ group['centroid']).max()) >= FACE_THRESHOLD:
                    member_id, name = ref_id, ref_name
                    break
            # The face closest to the centre is the chip's picture.
            best = max(group['members'], key=lambda m: float(m[2] @ group['centroid']))
            people.append(dict(id=pid, photos=len(photos), member_id=member_id, name=name, centroid=group['centroid'],
                               features=np.stack([v for _, _, v in group['members']][:40]),
                               face=[best[0], int(best[1])], photo_set=photos))
        people.sort(key=lambda p: (-p['photos'], p['id']))
        per_photo = []
        for digest in examples:
            count = sum(1 for p in people if digest in p['photo_set'])
            if count:
                per_photo.append(count)
        people_fraction = (len(per_photo) / indexed) if indexed else 0.0
        typical = int(np.median(per_photo)) if per_photo else 1
        ignore_look = album['options']['ignore_look']
        if ignore_look and not people:
            album['status'] = 'needs_people'
            return None

        # Look: the nearest examples plus a tiny scorer fitted on these fingerprints.
        example_set = set(examples)
        negatives = [d for d in album['negatives'] if d in emb and d not in example_set]
        others = self._spread([d for d in other_examples if d in emb and d not in example_set], 300)
        inside = album['inside']
        bg = self._spread([d for d in background if d in emb and d not in inside and d not in example_set], 300)
        scorer = None
        if len(negatives) + len(others) + len(bg) >= 5:
            try:
                from sklearn.linear_model import LogisticRegression
                rows = [matrix] + [np.stack([emb[d] for d in part]) for part in (negatives, others, bg) if part]
                x = np.concatenate(rows).astype(np.float64)
                y = np.array([1] * len(examples) + [0] * (len(negatives) + len(others) + len(bg)))
                weights = np.array([1.0] * len(examples) + [2.0] * len(negatives) + [1.0] * len(others) + [0.5] * len(bg))
                scorer = LogisticRegression(C=1.0, class_weight='balanced', max_iter=300)
                scorer.fit(x, y, sample_weight=weights)
            except Exception as exc:  # the nearest-example score still works without it
                self.logger.warning('Album scorer could not be fitted for %s: %s', album['cid'], exc)
                scorer = None
        negative_matrix = np.stack([emb[d] for d in negatives]).astype(np.float32) if negatives else None
        example_days = {dates[d] for d in examples if d in dates}
        mode = 'people' if people_fraction >= 0.6 else 'look' if people_fraction <= 0.3 or not people else 'mixed'
        return dict(cid=album['cid'], examples=examples, matrix=matrix, scorer=scorer, negatives=negative_matrix,
                    people=people, ignored_people=ignored_people, people_fraction=people_fraction, typical=typical,
                    days=example_days, mode=mode, ignore_look=ignore_look, indexed=indexed,
                    centroid=matrix.mean(axis=0) / max(float(np.linalg.norm(matrix.mean(axis=0))), 1e-8))

    def _score_album(self, model, hashes, candidates, faces, dates):
        """Confidence (0..1) that each candidate belongs to the album, plus its evidence."""
        count = len(hashes)
        sims = candidates @ model['matrix'].T
        k = min(3, sims.shape[1])
        top = np.sort(sims, axis=1)[:, -k:].mean(axis=1)
        knn = np.clip((top - 0.60) / 0.28, 0.0, 1.0)
        look = knn
        if model['scorer'] is not None:
            try:
                look = 0.5 * knn + 0.5 * model['scorer'].predict_proba(candidates.astype(np.float64))[:, 1]
            except Exception:
                look = knn
        if model['negatives'] is not None:
            closest_no = (candidates @ model['negatives'].T).max(axis=1)
            look = np.where(closest_no > sims.max(axis=1) + 0.02, look * 0.5, look)
        people = model['people']
        matched = np.zeros((count, len(people)), dtype=bool)
        face = np.zeros(count, dtype=np.float32)
        if people:
            owner = np.concatenate([np.full(len(p['features']), g) for g, p in enumerate(people)])
            stacked = np.concatenate([p['features'] for p in people])
            rows, which = [], []
            for j, digest in enumerate(hashes):
                found = faces.get(digest)
                if found is not None and len(found[1]):
                    rows.append(found[1])
                    which.extend([j] * len(found[1]))
            if rows:
                similarity = np.concatenate(rows) @ stacked.T
                best = np.stack([similarity[:, owner == g].max(axis=1) for g in range(len(people))], axis=1)
                np.logical_or.at(matched, np.asarray(which), best >= LEARNING_FACE_MATCH)
            hits = matched.sum(axis=1)
            needed = min(2, max(1, model['typical']))
            face = np.where(hits == 0, 0.0, np.where(hits >= needed, 1.0, 0.75)).astype(np.float32)
        day = np.zeros(count, dtype=np.float32)
        if model['days']:
            for j, digest in enumerate(hashes):
                value = dates.get(digest)
                if value is None:
                    continue
                if value in model['days']:
                    day[j] = 1.0
                elif value - 1 in model['days'] or value + 1 in model['days']:
                    day[j] = 0.5
        if model['ignore_look']:
            confidence = 0.9 * face + 0.1 * look
        else:
            weight = float(np.clip((model['people_fraction'] - 0.3) / 0.3, 0.0, 1.0)) if people else 0.0
            confidence = weight * (0.6 * face + 0.4 * look) + (1.0 - weight) * look
        confidence = np.minimum(1.0, confidence + 0.08 * day)
        return dict(confidence=confidence.astype(np.float32), look=np.asarray(look, np.float32), face=face,
                    matched=matched, day=day)

    @staticmethod
    def _learning_reasons(model, evidence, j):
        reasons = []
        people = model['people']
        hits = [people[g] for g in np.where(evidence['matched'][j])[0]] if people else []
        named = [p['name'] for p in hits if p['name']]
        unnamed = len(hits) - len(named)
        if named:
            text = named[0] if len(named) == 1 else ', '.join(named[:-1]) + ' and ' + named[-1]
            if unnamed:
                text += f' and {unnamed} other {"person" if unnamed == 1 else "people"} from this album'
            reasons.append(text + (' is in it' if len(named) == 1 and not unnamed else ' are in it'))
        elif unnamed == 1:
            reasons.append('Someone from this album is in it')
        elif unnamed > 1:
            reasons.append(f'{unnamed} people from this album are in it')
        look = float(evidence['look'][j])
        if look >= 0.8:
            reasons.append('Looks very like your examples')
        elif look >= 0.55:
            reasons.append('Looks like your examples')
        day = float(evidence['day'][j])
        if day >= 1.0:
            reasons.append('Taken the same day as some of your examples')
        elif day > 0:
            reasons.append('Taken a day apart from some of your examples')
        return reasons or ['A little like your examples']

    def _learning_compute(self, db, output, only=None, located=None):
        """Everything the learning albums know about one library, in one pass."""
        if located is None:
            located, by_path = self._learning_locations(db, output)
        else:
            located, by_path = located
        labels = self._learning_labels(db)
        auto = self._learning_auto_rows(db, output)
        inside_by = {}
        for digest, places in located.items():
            for place in places:
                if place['kind'] == 'album':
                    inside_by.setdefault(place['cid'], set()).add(digest)
        albums = {}
        for cid in self.categories:
            options = self.album_learning_options(cid)
            inside = inside_by.get(cid, set())
            examples = sorted(d for d in inside if labels.get(d, {}).get(cid) == 1)
            chosen = set(examples)
            automatic = sorted(d for d in inside if d not in chosen and auto.get(d, {}).get('category') == cid)
            unconfirmed = sorted(inside - chosen - set(automatic))
            negatives = sorted(d for d, value in labels.items() if value.get(cid) == -1)
            albums[cid] = dict(cid=cid, options=options, inside=inside, examples=examples, auto=automatic,
                               unconfirmed=unconfirmed, negatives=negatives, status='off' if not options['enabled'] else
                               'learning' if len(examples) >= LEARNING_MIN_EXAMPLES else 'needs_examples')
        # Never second-guess a photo you placed yourself.
        candidates = [d for d, places in located.items()
                      if not any(p['kind'] == 'user' for p in places)
                      and not any(v == 1 for v in labels.get(d, {}).values())]
        if only is not None:
            wanted = set(only)
            candidates = [d for d in candidates if d in wanted]
        active = [cid for cid, album in albums.items() if album['status'] == 'learning']
        result = dict(albums=albums, located=located, by_path=by_path, labels=labels, auto=auto,
                      candidates=candidates, models={}, evidence={}, scores={})
        if not active:
            return result
        all_examples = {d for cid in active for d in albums[cid]['examples']}
        other_examples = sorted({d for d, value in labels.items() if any(v == 1 for v in value.values())})
        background = self._spread([d for d in located if d not in all_examples], 600)
        needed = set(candidates) | all_examples | set(other_examples) | set(background)
        needed |= {d for cid in active for d in albums[cid]['negatives']}
        emb = self._learning_embeddings(db, needed)
        face_hashes = set(candidates) | all_examples
        faces = self._learning_faces(db, face_hashes)
        dates = self._learning_dates(db, face_hashes)
        references = self._learning_references(db)
        for cid in active:
            model = self._fit_album(albums[cid], emb, faces, dates, other_examples, background, references,
                                    self._learning_ignored(db, cid))
            if model is None:
                if albums[cid]['status'] == 'learning':  # examples without a fingerprint yet
                    albums[cid]['status'] = 'needs_examples'
                continue
            result['models'][cid] = model
        ready = [d for d in candidates if d in emb]
        if not ready or not result['models']:
            return result
        matrix = np.stack([emb[d] for d in ready]).astype(np.float32)
        for cid, model in result['models'].items():
            evidence = self._score_album(model, ready, matrix, faces, dates)
            result['evidence'][cid] = evidence
            for j, digest in enumerate(ready):
                result['scores'].setdefault(digest, {})[cid] = (float(evidence['confidence'][j]), j)
        result['ready'] = ready
        return result

    def _learning_decisions(self, data, digests):
        """For each photo: the album it surely belongs to (or None) and the albums it may belong to."""
        decisions = {}
        for digest in digests:
            scores = data['scores'].get(digest)
            if not scores:
                continue
            ranked = sorted(scores.items(), key=lambda item: -item[1][0])
            best_cid, (best, _) = ranked[0]
            second = ranked[1][1][0] if len(ranked) > 1 else 0.0
            sure_at, _ = self._learning_thresholds(data['albums'][best_cid]['options']['strictness'])
            inside = {p['cid'] for p in data['located'].get(digest, []) if p['kind'] == 'album'}
            sure = best_cid if best >= sure_at and second < best - 0.05 and best_cid not in inside else None
            maybe = []
            for cid, (value, _) in ranked:
                _, maybe_at = self._learning_thresholds(data['albums'][cid]['options']['strictness'])
                if value >= maybe_at and value >= best - 0.10 and cid not in inside \
                        and data['labels'].get(digest, {}).get(cid) != -1:
                    maybe.append(cid)
            decisions[digest] = dict(sure=sure, maybe=maybe, best=best_cid, confidence=best)
        return decisions

    # ------------------------------------------------------------------ what the app shows
    def _learning_signature(self, db, output, located):
        key = self._output_key(output)
        parts = [self.model_key, 'learning-v1', LEARNING_MIN_EXAMPLES,
                 sorted((d, p['relative']) for d, places in located[0].items() for p in places),
                 db.execute('SELECT COUNT(*),MAX(rowid),SUM(label),MAX(created) FROM category_examples WHERE model_key=?',
                            (self.model_key,)).fetchone(),
                 db.execute('SELECT COUNT(*),MAX(created),MAX(rowid) FROM album_auto WHERE output_root=?', (key,)).fetchone(),
                 db.execute('SELECT COUNT(*),MAX(created) FROM album_ignored_faces').fetchone(),
                 db.execute('SELECT COUNT(*),MAX(rowid) FROM face_index WHERE recipe=?', (self.FACE_INDEX_RECIPE,)).fetchone(),
                 db.execute('SELECT COUNT(*),MAX(rowid) FROM face_index_files WHERE recipe=?', (self.FACE_INDEX_RECIPE,)).fetchone(),
                 db.execute('SELECT COUNT(*),MAX(rowid) FROM family_references').fetchone(),
                 sorted(db.execute('SELECT id,name FROM family_members').fetchall()),
                 db.execute('SELECT COUNT(*) FROM media_info').fetchone(),
                 db.execute('SELECT COUNT(*),MAX(rowid) FROM embeddings WHERE model_key=?', (self.model_key,)).fetchone(),
                 self._learning_section(), self._category_name_entries(), sorted(self.categories.items())]
        return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()

    def _learning_view(self, output_folder):
        """The cached learning picture of a library: albums, review lists and chips."""
        output = Path(output_folder).expanduser().resolve()
        with self._connect() as db:
            located = self._learning_locations(db, output)
            signature = self._learning_signature(db, output, located)
            cache = getattr(self, '_learning_cache', None)
            if cache and cache[0] == signature:
                return cache[1]
            data = self._learning_compute(db, output, located=located)
            decisions = self._learning_decisions(data, data['candidates'])
            names, concepts = self._cached_concept_matrix(db)
            view = {}
            for cid, album in data['albums'].items():
                model = data['models'].get(cid)
                path_of = lambda d: next((p['path'] for p in data['located'].get(d, []) if p['kind'] in ('album', 'others')), None)
                review = []
                for digest in album['auto']:
                    row = data['auto'].get(digest, {})
                    path = path_of(digest)
                    if path:
                        review.append(dict(path=path, kind='auto', score=round(float(row.get('score', 0)), 3),
                                           reasons=row.get('reasons') or ['Added automatically']))
                suggested = []
                if model is not None:
                    evidence = data['evidence'][cid]
                    for digest, decision in decisions.items():
                        if cid in decision['maybe']:
                            value, j = data['scores'][digest][cid]
                            path = path_of(digest)
                            if path:
                                suggested.append(dict(path=path, kind='suggested', score=round(value, 3),
                                                      reasons=self._learning_reasons(model, evidence, j)))
                    suggested.sort(key=lambda item: -item['score'])
                review.extend(suggested[:LEARNING_MAX_REVIEW])
                words = []
                if model is not None and concepts is not None and concepts.shape[1] == model['centroid'].shape[0]:
                    scores = concepts @ model['centroid']
                    order = np.argsort(-scores)[:3]
                    # Only words nearly as fitting as the best one, so a background colour does not become a topic.
                    words = [names[i] for i in order if scores[i] >= scores[order[0]] - 0.015]
                people = []
                if model is not None:
                    for person in model['people'][:8]:
                        found = db.execute('SELECT thumbnail FROM face_index WHERE recipe=? AND file_hash=? AND face_idx=?',
                                           (self.FACE_INDEX_RECIPE, person['face'][0], person['face'][1])).fetchone()
                        people.append(dict(id=person['id'], name=person['name'] or '', photos=person['photos'],
                                           thumbnail=found[0] if found else ''))
                ignored = [dict(id=pid, thumbnail=thumb) for pid, _, thumb in self._learning_ignored(db, cid)]
                view[cid] = dict(
                    status=album['status'], options=album['options'], examples=len(album['examples']),
                    examples_ready=album.get('examples_ready', len(album['examples'])),
                    needed=max(0, LEARNING_MIN_EXAMPLES - len(album['examples'])),
                    unconfirmed=len(album['unconfirmed']), auto=len(album['auto']),
                    suggested=len(suggested), review=review,
                    mode=model['mode'] if model else '', people=people, ignored=ignored,
                    look_words=words, ignore_look=album['options']['ignore_look'],
                    faces_checked=model['indexed'] if model else 0)
            self._learning_cache = (signature, view)
            return view

    def learning_overview(self, output_folder):
        """Short per-album summary for the app's state (counts only)."""
        try:
            view = self._learning_view(output_folder)
        except Exception:
            self.logger.exception('Could not prepare learning albums')
            return {}
        return {cid: dict(status=v['status'], examples=v['examples'], needed=v['needed'], auto=v['auto'],
                          suggested=v['suggested'], review=v['auto'] + v['suggested'], unconfirmed=v['unconfirmed'],
                          mode=v['mode'], enabled=v['options']['enabled'])
                for cid, v in view.items()}

    def album_learning_details(self, output_folder, cid):
        if cid not in self.categories:
            raise ValueError('This album is no longer available.')
        return copy.deepcopy(self._learning_view(output_folder).get(cid, {}))

    # ------------------------------------------------------------------ preparing photos (lock held)
    def _learning_index_faces(self, db, output, located, hashes, event=None, progress=None):
        """Look at the faces of these photos once (same index as new-people suggestions)."""
        recipe = self.FACE_INDEX_RECIPE
        done = set()
        for chunk in self._learning_chunks(hashes):
            marks = ','.join('?' * len(chunk))
            done.update(r[0] for r in db.execute(
                f'SELECT file_hash FROM face_index_files WHERE recipe=? AND file_hash IN ({marks})', (recipe, *chunk)))
        pending = [d for d in dict.fromkeys(hashes) if d not in done and located.get(d)]
        errors = []
        if not pending:
            return errors
        try:
            self._ensure_face_models(event)
        except ScanCancelled:
            raise
        except Exception as exc:
            return [dict(path='', stage='faces', error=f'Face models are not available, so albums match on looks only: {exc}')]
        for index, digest in enumerate(pending):
            _cancelled(event)
            path = located[digest][0]['path']
            try:
                stamp = self._fingerprint(path)
                found = self._extract_faces(path, event, include_thumbnails=True)
                if self._fingerprint(path) != stamp:
                    raise OSError('The photo changed while its faces were being found.')
                self._store_face_index(db, digest, found)
                db.commit()
            except ScanCancelled:
                raise
            except Exception as exc:
                errors.append(dict(path=path, stage='faces', error=str(exc)))
            if progress:
                progress(index + 1, len(pending), 'Looking at faces for your learning albums')
        return errors

    def _learning_register_dropped(self, db, output, located, cids, event=None, progress=None):
        """Photos you dropped into an album folder yourself (File Explorer) become its examples."""
        tracked = {os.path.normcase(str(Path(p['path']).resolve())) for places in located.values() for p in places}
        found = []
        for cid in cids:
            for path in self._folder_images(output, self.category_folder(cid)):
                if os.path.normcase(str(Path(path).resolve())) not in tracked:
                    found.append((cid, path))
        added = 0
        for index, (cid, path) in enumerate(found):
            _cancelled(event)
            try:
                digest = self._learning_register_file(db, output, path, event)
                self._learn_category(db, digest, cid)
                db.commit()
                added += 1
            except ScanCancelled:
                raise
            except Exception as exc:
                self.logger.warning('Could not learn from %s: %s', path, exc)
            if progress:
                progress(index + 1, len(found), 'Learning from photos you added to albums yourself')
        return added

    def _learning_register_file(self, db, output, path, event=None):
        """Track a photo that is in the library but was put there outside the app; compute its fingerprint."""
        p = Path(path)
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
            raise OSError('Not a supported photo file.')
        digest, _ = self._scan_hash(db, p, event)
        self._record_output(db, output, digest, p, canonical=False)
        key = self._output_key(output)
        canonical = db.execute('SELECT relative_path FROM outputs WHERE output_root=? AND file_hash=?', (key, digest)).fetchone()
        if canonical is None or self._safe_tracked_path(output, canonical[0]) is None:
            self._record_output(db, output, digest, p, canonical=True)
        if self._cached_embedding(db, digest) is None:
            if self.model is None:
                self.load_model(self.device_preference)
            stamp = self._fingerprint(p)
            vector = self._encode_adaptive([self._prepare_image(p)], event)[0]
            if self._fingerprint(p) != stamp:
                raise OSError('The photo changed while it was being read.')
            self._save_embedding(db, digest, vector)
        return digest

    # ------------------------------------------------------------------ after a scan (scan lock held)
    def _learning_after_scan(self, output, hashes, event=None, progress=None):
        """Sure matches among the new photos go straight into their learning album (Undo available)."""
        report = dict(learning_auto=0, learning_auto_albums={}, learning_maybe=0, learning_learned_dropped=0,
                      learning_errors=[], learning_from={})
        with self._connect() as db:
            located = self._learning_locations(db, output)
            enabled = [cid for cid in self.categories if self.album_learning_options(cid)['enabled']]
            if enabled:
                report['learning_learned_dropped'] = self._learning_register_dropped(db, output, located[0], enabled, event, progress)
                if report['learning_learned_dropped']:
                    located = self._learning_locations(db, output)
            labels = self._learning_labels(db)
            examples = set()
            for cid in enabled:
                inside = {d for d, places in located[0].items()
                          if any(p['kind'] == 'album' and p['cid'] == cid for p in places)}
                chosen = {d for d in inside if labels.get(d, {}).get(cid) == 1}
                if len(chosen) >= LEARNING_MIN_EXAMPLES:
                    examples |= chosen
            if not examples:
                return report
            report['learning_errors'] = self._learning_index_faces(db, output, located[0], sorted(examples | set(hashes)), event, progress)
            data = self._learning_compute(db, output, only=hashes, located=located)
            decisions = self._learning_decisions(data, data['candidates'])
            moves, rows = [], []
            for digest, decision in decisions.items():
                _cancelled(event)
                cid = decision['sure']
                if cid is None:
                    if decision['maybe']:
                        report['learning_maybe'] += 1
                    continue
                source = next((p for p in data['located'][digest] if p['kind'] in ('album', 'others')), None)
                if source is None:
                    continue
                try:
                    old = Path(source['path'])
                    destination = self._move_managed_copy(db, output, old, self._subdirectory(output, [self.category_folder(cid)]),
                                                          digest, event)
                    value, j = data['scores'][digest][cid]
                    reasons = self._learning_reasons(data['models'][cid], data['evidence'][cid], j)
                    new_rel = destination.resolve().relative_to(Path(output).resolve()).as_posix()
                    moves.append(dict(old_rel=source['relative'], new_rel=new_rel, hash=digest))
                    row = (self._output_key(output), digest, cid, float(value), json.dumps(reasons), source['relative'], time.time())
                    db.execute('INSERT OR REPLACE INTO album_auto VALUES(?,?,?,?,?,?,?)', row)
                    rows.append(list(row))
                    shown = self.category_display(cid)
                    report['learning_auto_albums'][shown] = report['learning_auto_albums'].get(shown, 0) + 1
                    came_from = self.category_display(source['cid']) if source['kind'] == 'album' else 'Others'
                    report['learning_from'][came_from] = report['learning_from'].get(came_from, 0) + 1
                    report['learning_auto'] += 1
                    self.logger.info('Learning album %s took new photo %s', cid, destination)
                    if old.parent.parent == Path(output).resolve() / 'Others' and re.fullmatch(r'cluster_\d+', old.parent.name):
                        try:
                            old.parent.rmdir()
                        except OSError:
                            pass
                except ScanCancelled:
                    raise
                except Exception as exc:
                    report['learning_errors'].append(dict(path=source['path'], stage='learning album', error=str(exc)))
            if moves:
                count = len(moves)
                self._record_action(db, output, 'learning_auto', dict(
                    moves=moves, rows=rows,
                    label=f'Sort {count} new photo{"" if count == 1 else "s"} into learning albums'))
            db.commit()
        self._learning_cache = None
        return report

    # ------------------------------------------------------------------ your decisions
    def _learning_paths_to_hashes(self, located, by_path, paths):
        result = []
        for value in dict.fromkeys(str(p) for p in paths):
            digest = by_path.get(os.path.normcase(str(Path(value).resolve())))
            if digest is None:
                raise ValueError('A photo in this review is no longer in the library. Refresh and try again.')
            result.append(digest)
        return result

    def review_album_photos(self, output_folder, cid, accept=(), reject=(), cancel_event=None):
        """Accept photos into an album (they become examples) or reject them (they teach "not this")."""
        if cid not in self.categories:
            raise ValueError('This album is no longer available.')
        output = self.validate_paths([], output_folder)
        accept, reject = list(accept or []), list(reject or [])
        if not accept and not reject:
            raise ValueError('Choose photos to accept or reject.')
        report = dict(accepted=0, rejected=0, errors=[])
        with self._exclusive(), self._connect() as db:
            located, by_path = self._learning_locations(db, output)
            take = self._learning_paths_to_hashes(located, by_path, accept)
            drop = [d for d in self._learning_paths_to_hashes(located, by_path, reject) if d not in set(take)]
            hashes = list(dict.fromkeys(take + drop))
            key = self._output_key(output)
            learning_before = self._learning_snapshot(db, hashes)
            auto_before = [list(r) for d in hashes for r in db.execute(
                'SELECT output_root,file_hash,category,score,reasons,previous_rel,created FROM album_auto '
                'WHERE output_root=? AND file_hash=?', (key, d))]
            auto = self._learning_auto_rows(db, output)
            album_dir = self._subdirectory(output, [self.category_folder(cid)])
            moves = []

            def move(digest, place, directory):
                destination = self._move_managed_copy(db, output, Path(place['path']), directory, digest, cancel_event)
                moves.append(dict(old_rel=place['relative'], hash=digest,
                                  new_rel=destination.resolve().relative_to(output).as_posix()))
                old = Path(place['path'])
                if old.parent.parent == output / 'Others' and re.fullmatch(r'cluster_\d+', old.parent.name):
                    try:
                        old.parent.rmdir()
                    except OSError:
                        pass
            try:
                for digest in take:
                    _cancelled(cancel_event)
                    places = located.get(digest, [])
                    try:
                        here = next((p for p in places if p['kind'] == 'album' and p['cid'] == cid), None)
                        previous = None
                        if here is None:
                            place = next((p for p in places if p['kind'] in ('album', 'others')), None)
                            if place is None:
                                raise ValueError('This photo is in a folder you made yourself; move it in the app instead.')
                            previous = place['cid']
                            move(digest, place, album_dir)
                        self._learn_category(db, digest, cid, previous_category=previous)
                        db.execute('DELETE FROM album_auto WHERE output_root=? AND file_hash=?', (key, digest))
                        report['accepted'] += 1
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        report['errors'].append(dict(path=places[0]['path'] if places else '', stage='accept', error=str(exc)))
                for digest in drop:
                    _cancelled(cancel_event)
                    places = located.get(digest, [])
                    try:
                        db.execute('INSERT OR REPLACE INTO category_examples VALUES(?,?,?,?,?)',
                                   (self.model_key, digest, cid, -1, time.time()))
                        here = next((p for p in places if p['kind'] == 'album' and p['cid'] == cid), None)
                        row = auto.get(digest)
                        if here is not None and row and row['category'] == cid:
                            # The app put it here by itself: take it back where it came from.
                            back = Path(row['previous_rel']).parts
                            folder = back[0] if back else 'Others'
                            owner = self._folder_owner(folder) if folder != 'Others' else None
                            if folder != 'Others' and (owner is None or owner == cid):
                                folder = 'Others'
                            move(digest, here, self._subdirectory(output, [folder]))
                            db.execute('DELETE FROM album_auto WHERE output_root=? AND file_hash=?', (key, digest))
                        report['rejected'] += 1
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        report['errors'].append(dict(path=places[0]['path'] if places else '', stage='reject', error=str(exc)))
            finally:
                self._learned_vectors_cache = None
                if report['accepted'] or report['rejected']:
                    shown = self.category_display(cid)
                    parts = []
                    if report['accepted']:
                        count = report['accepted']
                        parts.append(f'add {count} photo{"" if count == 1 else "s"} to {shown}')
                    if report['rejected']:
                        count = report['rejected']
                        parts.append(f'mark {count} photo{"" if count == 1 else "s"} as not for {shown}')
                    label = ' and '.join(parts)
                    label = label[0].upper() + label[1:]
                    self._record_action(db, output, 'learning_review', dict(
                        moves=moves, hashes=hashes, learning_before=learning_before, auto_before=auto_before, label=label))
                db.commit()
        self._learning_cache = None
        return report

    def teach_album_from_contents(self, output_folder, cid):
        """Photos already in the album (sorted there before) become examples too."""
        if cid not in self.categories:
            raise ValueError('This album is no longer available.')
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            data = self._learning_compute(db, output)
            album = data['albums'][cid]
            hashes = list(album['unconfirmed']) + list(album['auto'])
            if not hashes:
                return dict(taught=0)
            key = self._output_key(output)
            learning_before = self._learning_snapshot(db, hashes)
            auto_before = [list(r) for d in hashes for r in db.execute(
                'SELECT output_root,file_hash,category,score,reasons,previous_rel,created FROM album_auto '
                'WHERE output_root=? AND file_hash=?', (key, d))]
            for digest in hashes:
                self._learn_category(db, digest, cid)
                db.execute('DELETE FROM album_auto WHERE output_root=? AND file_hash=?', (key, digest))
            self._record_action(db, output, 'learning_review', dict(
                moves=[], hashes=hashes, learning_before=learning_before, auto_before=auto_before,
                label=f'Teach {self.category_display(cid)} from {len(hashes)} photos already in it'))
        self._learning_cache = None
        return dict(taught=len(hashes))

    def ignore_album_person(self, output_folder, cid, person_id):
        if cid not in self.categories:
            raise ValueError('This album is no longer available.')
        output = Path(output_folder).expanduser().resolve()
        with self._exclusive(), self._connect() as db:
            data = self._learning_compute(db, output)
            model = data['models'].get(cid)
            person = next((p for p in (model['people'] if model else []) if p['id'] == person_id), None)
            if person is None:
                raise ValueError('This person is no longer part of the album. Refresh and try again.')
            found = db.execute('SELECT thumbnail FROM face_index WHERE recipe=? AND file_hash=? AND face_idx=?',
                               (self.FACE_INDEX_RECIPE, person['face'][0], person['face'][1])).fetchone()
            db.execute('INSERT OR REPLACE INTO album_ignored_faces VALUES(?,?,?,?,?)',
                       (cid, person_id, np.asarray(person['centroid'], dtype='<f4').tobytes(), found[0] if found else '', time.time()))
        self._learning_cache = None
        return True

    def restore_album_person(self, cid, person_id=None):
        with self._exclusive(), self._connect() as db:
            if person_id:
                db.execute('DELETE FROM album_ignored_faces WHERE category=? AND id=?', (cid, person_id))
            else:
                db.execute('DELETE FROM album_ignored_faces WHERE category=?', (cid,))
        self._learning_cache = None
        return True

    # ------------------------------------------------------------------ new learning albums
    def _free_album_id(self, text):
        """A new internal album id for a shown name (the id never changes afterwards)."""
        try:
            base = sanitize_name(re.sub(r'[/\\:]+', ' ', text).replace('..', ' '))
        except ValueError:
            base = 'album'  # names in other alphabets keep their shown name and folder
        if base in {'family', 'others'}:
            base = base + '_album'
        cid, counter = base, 2
        while cid in self.categories or cid in self._category_name_entries():
            cid = f'{base}_{counter}'
            counter += 1
        return cid

    def _new_album_identity(self, output, name):
        shown = self._album_display_name(name)
        if any(self.category_display(c).casefold() == shown.casefold() for c in self.categories):
            raise ValueError(f'An album called "{shown}" already exists. Use Move to add photos to it.')
        folder = folder_display_name(shown)
        return self._free_album_id(shown), shown, folder

    def create_album_from_photos(self, output_folder, name, paths, cancel_event=None, progress_callback=None):
        """Make a new album from the photos you picked. They become its first examples."""
        output = self.validate_paths([], output_folder)
        if not paths:
            raise ValueError('Select photos first.')
        with self._exclusive():
            cid, shown, folder = self._new_album_identity(output, name)
            self._check_album_name_free(output, cid, shown, folder)
            categories_before = dict(self.categories)
            updated = dict(self.categories)
            updated[cid] = shown
            self._write_categories(updated)
            names_before = self._category_name_entries().get(cid)
            if folder != cid or shown != cid.replace('_', ' '):
                self._set_category_name_entries({cid: dict(name=shown, folder=folder)})
            self._write_learning_options({cid: dict(enabled=True, text_matching=False, strictness=50)})
            definition = dict(cid=cid, categories_before=categories_before, names_before=names_before,
                              folder=folder, created_folder=True)
            try:
                moved = self._move_images_to_category(paths, output, cid, cancel_event)
            except BaseException:
                self._undo_learning_album_definition(output, definition)
                raise
            if not moved:
                self._undo_learning_album_definition(output, definition)
                problem = self.last_move_errors[0]['error'] if self.last_move_errors else 'they are no longer in the library'
                raise ValueError(f'The photos could not be moved into the new album: {problem}')
            with self._connect() as db:
                # One Undo removes the album again: re-label the move as the album's creation.
                row = db.execute("SELECT id,payload FROM action_journal WHERE output_root=? AND kind='move' AND undone=0 "
                                 'ORDER BY id DESC LIMIT 1', (self._output_key(output),)).fetchone()
                payload = json.loads(row[1]) if row else dict(moves=[], learning_before=[], learning_hashes=[])
                payload.update(cid=cid, categories_before=categories_before, names_before=names_before, folder=folder,
                               created_folder=True, label=f'Make the album "{shown}" from {len(moved)} photos')
                if row:
                    db.execute("UPDATE action_journal SET kind='learning_album',payload=?,label=? WHERE id=?",
                               (json.dumps(payload, allow_nan=False), payload['label'], row[0]))
                else:
                    self._record_action(db, output, 'learning_album', payload)
            errors = list(self.last_move_errors)
            report = self._learning_prepare(output, [cid], cancel_event, progress_callback)
        report.update(album=cid, display=shown, moved=len(moved), errors=errors + report.get('errors', []))
        return report

    def unregistered_folders(self, output_folder):
        """Folders you made in the library yourself (not albums yet), with their photo counts."""
        output = Path(output_folder).expanduser().resolve()
        result = []
        if not output.is_dir():
            return result
        for entry in sorted(output.iterdir(), key=lambda p: p.name.casefold()):
            if (not entry.is_dir() or entry.is_symlink() or entry.name.startswith('.')
                    or entry.name.casefold() in ('others', 'family') or self._folder_owner(entry.name)):
                continue
            count = len(self._folder_images(output, entry.name))
            if count:
                result.append(dict(folder=entry.name, count=count))
        return result

    def adopt_folder_as_album(self, output_folder, folder, cancel_event=None, progress_callback=None):
        """Turn a folder you made in File Explorer into a learning album; its photos are the examples."""
        output = self.validate_paths([], output_folder)
        if not any(row['folder'] == folder for row in self.unregistered_folders(output)):
            raise ValueError('This folder is no longer in the library, or it is already an album.')
        try:
            if folder_display_name(folder) != folder:
                raise ValueError('reserved')
        except ValueError:
            raise ValueError(f'The folder name "{folder}" cannot be used for an album. Rename the folder in File Explorer '
                             '(letters, numbers and spaces work best), then try again.') from None
        with self._exclusive():
            cid = self._free_album_id(folder)
            shown = self._album_display_name(folder)
            for other in self.categories:
                if self.category_display(other).casefold() == shown.casefold():
                    raise ValueError(f'An album called "{shown}" already exists. Rename the folder or merge it in the app.')
            categories_before = dict(self.categories)
            names_before = self._category_name_entries().get(cid)
            updated = dict(self.categories)
            updated[cid] = shown
            self._write_categories(updated)
            if folder != cid:
                self._set_category_name_entries({cid: dict(name=shown, folder=folder)})
            self._write_learning_options({cid: dict(enabled=True, text_matching=False, strictness=50)})
            paths = self._folder_images(output, folder)
            hashes, errors = [], []
            with self._connect() as db:
                try:
                    for index, path in enumerate(paths):
                        _cancelled(cancel_event)
                        try:
                            hashes.append(self._learning_register_file(db, output, path, cancel_event))
                        except ScanCancelled:
                            raise
                        except Exception as exc:
                            errors.append(dict(path=path, stage='learn', error=str(exc)))
                        if progress_callback:
                            progress_callback(index + 1, len(paths), f'Learning from the photos in {folder}')
                    hashes = list(dict.fromkeys(hashes))
                    learning_before = self._learning_snapshot(db, hashes)
                    for digest in hashes:
                        self._learn_category(db, digest, cid)
                    self._record_action(db, output, 'learning_album', dict(
                        moves=[], learning_before=learning_before, learning_hashes=hashes, cid=cid,
                        categories_before=categories_before, names_before=names_before, folder=folder,
                        created_folder=False, label=f'Make the folder "{folder}" a learning album'))
                except BaseException:
                    db.rollback()
                    self._undo_learning_album_definition(output, dict(cid=cid, categories_before=categories_before,
                                                                      names_before=names_before, folder=folder,
                                                                      created_folder=False))
                    raise
            copies = 0
            with self._connect() as db:
                located, _ = self._learning_locations(db, output)
                copies = sum(1 for d in hashes if any(p['folder'] != folder for p in located.get(d, [])))
            report = self._learning_prepare(output, [cid], cancel_event, progress_callback)
        report.update(album=cid, display=shown, learned=len(hashes), also_elsewhere=copies,
                      errors=errors + report.get('errors', []))
        return report

    def _learning_prepare(self, output, cids, event=None, progress=None):
        """Lock held: learn from dropped-in photos and look at faces, so suggestions are ready."""
        report = dict(errors=[], learned_dropped=0)
        with self._connect() as db:
            located = self._learning_locations(db, output)
            report['learned_dropped'] = self._learning_register_dropped(db, output, located[0], cids, event, progress)
            if report['learned_dropped']:
                located = self._learning_locations(db, output)
            # Faces of the examples first. Only albums about people need every photo's faces.
            labels = self._learning_labels(db)
            examples = sorted({d for d, places in located[0].items() for p in places
                               if p['kind'] == 'album' and p['cid'] in cids and labels.get(d, {}).get(p['cid']) == 1})
            report['errors'] = self._learning_index_faces(db, output, located[0], examples, event, progress)
            data = self._learning_compute(db, output, only=[], located=located)
            if any(data['models'].get(cid, {}).get('people') for cid in cids):
                report['errors'] += self._learning_index_faces(db, output, located[0], sorted(located[0]), event, progress)
        if data['models']:
            try:  # the "about" words under an album need the concept vocabulary once
                self._base_concept_embeddings(event)
            except ScanCancelled:
                raise
            except Exception as exc:
                self.logger.warning('Album words are not available: %s', exc)
        self._learning_cache = None
        view = self._learning_view(output)
        report['suggested'] = {self.category_display(cid): view.get(cid, {}).get('suggested', 0) for cid in cids}
        report['status'] = {cid: view.get(cid, {}).get('status', '') for cid in cids}
        return report

    def find_album_matches(self, output_folder, cid=None, cancel_event=None, progress_callback=None):
        """"Look for more": learn from dropped-in photos, check faces, then refresh suggestions."""
        output = self.validate_paths([], output_folder)
        if cid is not None and cid not in self.categories:
            raise ValueError('This album is no longer available.')
        with self._exclusive():
            cids = [cid] if cid else [c for c in self.categories if self.album_learning_options(c)['enabled']]
            return self._learning_prepare(output, cids, cancel_event, progress_callback)

    # ------------------------------------------------------------------ Undo
    def _undo_learning_album_definition(self, output, payload):
        cid = payload['cid']
        before = payload.get('categories_before') or {}
        if cid not in before and cid in self.categories:
            updated = dict(self.categories)
            updated.pop(cid, None)
            self._write_categories(updated)
        self._set_category_name_entries({cid: payload.get('names_before')})
        self._write_learning_options({cid: None})
        if payload.get('created_folder') and payload.get('folder'):
            try:
                self._subdirectory(output, [payload['folder']]).rmdir()  # only when left empty
            except OSError:
                pass
        self._learning_cache = None

    def _undo_learning_action(self, db, output, kind, payload, event=None):
        key = self._output_key(output)
        if kind == 'learning_auto':
            report = self._undo_move_action(db, output, dict(moves=payload.get('moves', []), restore_learning=False), event)
            if not report['errors']:
                for row in payload.get('rows', []):
                    db.execute('DELETE FROM album_auto WHERE output_root=? AND file_hash=? AND category=?', (key, row[1], row[2]))
            self._learning_cache = None
            return report
        if kind == 'learning_review':
            report = self._undo_move_action(db, output, dict(moves=payload.get('moves', []), restore_learning=False), event)
            if report['errors']:
                return report
            hashes = payload.get('hashes', [])
            self._restore_learning_snapshot(db, payload.get('learning_before', []), hashes)
            for digest in hashes:
                db.execute('DELETE FROM album_auto WHERE output_root=? AND file_hash=?', (key, digest))
            for row in payload.get('auto_before', []):
                db.execute('INSERT OR REPLACE INTO album_auto VALUES(?,?,?,?,?,?,?)', tuple(row))
            self._learned_vectors_cache = None
            self._learning_cache = None
            return report
        if kind == 'learning_album':
            report = self._undo_move_action(db, output, dict(moves=payload.get('moves', []), restore_learning=False), event)
            if report['errors']:
                return report
            self._restore_learning_snapshot(db, payload.get('learning_before', []),
                                            payload.get('learning_hashes') or [m['hash'] for m in payload.get('moves', [])])
            db.commit()
            self._undo_learning_album_definition(output, payload)
            return report
        raise ValueError('This saved action cannot be undone by this version.')
# END V1_6 LEARNING ALBUMS


class ImageSorterEngine(LearningAlbumFeatures, PicSortFeatures, OfflineFeatures, PeopleDiscoveryFeatures, CategoryManagementFeatures, VisualIntelligenceFeatures, PhotoManagementFeatures, EngineFeatures):
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k",
                 data_dir=None, device="auto", batch_size=16, resource_dir=None, offline=None,
                 settings_path=None):
        self._setup_runtime(data_dir, resource_dir=resource_dir, offline=offline, settings_path=settings_path)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "sorter.log"
        self.cache_path = self.data_dir / "embeddings.db"
        self.categories_path = self.data_dir / CATEGORIES_FILE
        self.report_path = self.data_dir / "last_scan_report.json"
        # Preferences live in settings.json next to the app (see PicSortFeatures).
        self.preferences_path = self.settings_path
        self._preferences_lock = self._settings_lock
        self.startup_warnings = []
        self.last_move_errors = []
        self.logger = logging.getLogger(f"smart_sorter.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = RotatingFileHandler(self.log_path, maxBytes=2_000_000, backupCount=2,
                                      encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(handler)
        self.model_name, self.pretrained = model_name, pretrained
        self.device_preference = device
        self.device = "cpu"
        self.batch_size = max(1, min(int(batch_size), 128))
        self.model = self.preprocess = self.tokenizer = self.torch = None
        self._text_cache = None
        self._concept_cache = None
        self._learning_cache = None
        self._embedding_dim = None
        self._run_lock = threading.Lock()
        self._face_lock = threading.Lock()
        self._face_detector = self._face_recognizer = self._cv = None
        self._run_warnings = []
        try:
            clip_version = importlib.metadata.version("open_clip_torch")
        except importlib.metadata.PackageNotFoundError:
            clip_version = "unknown"
        # An encoder/preprocessing change invalidates embeddings, category edits do not.
        identity = f"{model_name}|{pretrained}|open_clip={clip_version}|exif-rgb-v1"
        self.model_key = hashlib.sha256(identity.encode()).hexdigest()
        try:
            self.categories = self.load_categories()
            self._backup_v13_database()
            self._backup_v14_database()
            self._backup_v15_database()
            self._initialize_database()
            try:
                self._apply_people_settings()
                self.sync_people_settings()
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                self._runtime_notices.append(f'People names could not be synchronised with settings.json: {exc}')
            self._finish_runtime_setup()
        except Exception:
            self.close()
            raise

    @property
    def device_label(self):
        if self.model is None:
            return "Model loads on first scan (Auto / CPU / CUDA)"
        if self.device == "cuda" and self.torch is not None:
            try:
                return f"CUDA: {self.torch.cuda.get_device_name(0)}"
            except Exception:
                return "CUDA GPU"
        return "CPU"

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.cache_path), timeout=15)
        try:
            conn.execute("PRAGMA busy_timeout=15000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_database(self):
        try:
            with self._connect() as db:
                db.execute("CREATE TABLE IF NOT EXISTS embeddings (model_key TEXT NOT NULL, "
                           "file_hash TEXT NOT NULL, dimension INTEGER NOT NULL, vector BLOB NOT NULL, "
                           "PRIMARY KEY (model_key, file_hash))")
                db.execute("CREATE TABLE IF NOT EXISTS outputs (output_root TEXT NOT NULL, "
                           "file_hash TEXT NOT NULL, relative_path TEXT NOT NULL, "
                           "PRIMARY KEY (output_root, file_hash))")
                db.execute("CREATE INDEX IF NOT EXISTS outputs_path ON outputs(output_root, relative_path)")
                db.execute("CREATE TABLE IF NOT EXISTS semantic_vectors (cache_key TEXT PRIMARY KEY, "
                           "rows INTEGER NOT NULL, dimension INTEGER NOT NULL, vector BLOB NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS cluster_names (output_root TEXT NOT NULL, "
                           "group_name TEXT NOT NULL, signature TEXT NOT NULL, suggestions TEXT NOT NULL, "
                           "PRIMARY KEY (output_root, group_name))")
                # Query required columns now, to catch incompatible files before scanning.
                db.execute("SELECT model_key,file_hash,dimension,vector FROM embeddings LIMIT 1")
                db.execute("SELECT output_root,file_hash,relative_path FROM outputs LIMIT 1")
                # Additive migration: V1.2 categories, CLIP vectors and canonical outputs survive.
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS output_files (
                        output_root TEXT NOT NULL, relative_path TEXT NOT NULL,
                        file_hash TEXT NOT NULL, PRIMARY KEY(output_root,relative_path));
                    CREATE INDEX IF NOT EXISTS output_files_hash ON output_files(output_root,file_hash);
                    CREATE TABLE IF NOT EXISTS input_occurrences (
                        output_root TEXT NOT NULL, source_key TEXT NOT NULL,
                        source_path TEXT NOT NULL, file_hash TEXT NOT NULL,
                        decision TEXT NOT NULL, relative_path TEXT,
                        PRIMARY KEY(output_root,source_key));
                    CREATE INDEX IF NOT EXISTS occurrence_hash ON input_occurrences(output_root,file_hash);
                    CREATE TABLE IF NOT EXISTS family_members (
                        id TEXT PRIMARY KEY, name TEXT NOT NULL, created REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS family_references (
                        id TEXT PRIMARY KEY, member_id TEXT NOT NULL,
                        file_hash TEXT NOT NULL, feature BLOB NOT NULL, thumbnail TEXT NOT NULL,
                        face_index INTEGER NOT NULL DEFAULT 0, source_name TEXT NOT NULL DEFAULT '',
                        UNIQUE(member_id,file_hash));
                    CREATE TABLE IF NOT EXISTS family_matches (
                        output_root TEXT NOT NULL, file_hash TEXT NOT NULL,
                        member_id TEXT NOT NULL, score REAL NOT NULL,
                        PRIMARY KEY(output_root,file_hash,member_id));
                    CREATE TABLE IF NOT EXISTS family_checks (
                        file_hash TEXT NOT NULL, signature TEXT NOT NULL,
                        matches TEXT NOT NULL, face_count INTEGER NOT NULL,
                        PRIMARY KEY(file_hash,signature));
                    INSERT OR IGNORE INTO output_files SELECT output_root,relative_path,file_hash FROM outputs;
                ''')
                self._initialize_v14_database(db)
                self._initialize_photo_management_database(db)
                self._initialize_visual_database(db)
                self._initialize_people_discovery(db)
                self._initialize_category_management(db)
                self._initialize_offline_database(db)
                self._initialize_pic_sort_database(db)
                self._initialize_learning_database(db)
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(
                f"Cannot open the cache/index at {self.cache_path}. Close other sorter windows. "
                "If it is damaged, keep a backup and rename embeddings.db before restarting. "
                "This also resets saved output tracking; your photographs are untouched."
            ) from exc

    def _backup_v13_database(self):
        """Make one consistent pre-upgrade backup; never overwrite an earlier one."""
        if not self.cache_path.is_file():
            return
        backup = self.data_dir / "embeddings.pre_v1_4.db"
        if backup.exists():
            return
        with sqlite3.connect(str(self.cache_path), timeout=15) as source:
            upgraded = source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='media_info'").fetchone()
            if upgraded:
                return
            # SQLite backup includes a live journal consistently, unlike copying bytes.
            with sqlite3.connect(str(backup)) as destination:
                source.backup(destination)

    def _backup_v14_database(self):
        """Take one consistent pre-V1.5 snapshot before additive schema upgrades."""
        if not self.cache_path.is_file():
            return
        backup = self.data_dir / "embeddings.pre_v1_5.db"
        if backup.exists():
            return
        with sqlite3.connect(str(self.cache_path), timeout=15) as source:
            if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='photo_captions'").fetchone():
                return
            with sqlite3.connect(str(backup)) as destination:
                source.backup(destination)

    def _backup_v15_database(self):
        if not self.cache_path.is_file():
            return
        backup = self.data_dir / 'embeddings.pre_v1_5_1.db'
        if backup.exists():
            return
        with closing(sqlite3.connect(str(self.cache_path), timeout=15)) as source:
            if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_presence'").fetchone():
                return
            with closing(sqlite3.connect(str(backup))) as destination:
                source.backup(destination)

    def get_preferences(self):
        """All of settings.json (a copy)."""
        return self._read_settings_file()

    def set_preferences(self, preferences):
        if not isinstance(preferences, dict):
            raise ValueError('Settings must be a dictionary.')
        allowed = {'theme', 'density', 'inspector_open', 'timeline', 'sort', 'output_folder',
                   'advanced_settings', 'onboarding_complete', 'sidebar_mode', 'sidebar_width',
                   'inspector_width', 'collapsed_sections', 'focus_mode', 'hide_empty_categories',
                   'pinned_categories', 'strict_offline', 'defaults_choice', 'categories_onboarded'}
        updated = {}
        for key, value in preferences.items():
            if key in allowed:
                if key == 'sidebar_mode' and value not in ('expanded', 'compact', 'hidden'):
                    raise ValueError('Choose an expanded, compact, or hidden sidebar.')
                if key in ('sidebar_width', 'inspector_width'):
                    low, high = (170, 360) if key == 'sidebar_width' else (220, 440)
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                        raise ValueError('Panel width must be a finite number.')
                    value = max(low, min(high, int(value)))
                if key in ('focus_mode', 'hide_empty_categories', 'strict_offline', 'categories_onboarded') and type(value) is not bool:
                    raise ValueError('This setting must be true or false.')
                if key == 'collapsed_sections':
                    if not isinstance(value, dict) or any(k not in ('people', 'albums', 'discoveries') or type(v) is not bool for k, v in value.items()):
                        raise ValueError('Invalid navigation section state.')
                if key == 'pinned_categories':
                    if not isinstance(value, list) or len(value) > 500 or any(not isinstance(v, str) for v in value):
                        raise ValueError('Invalid pinned categories.')
                    value = list(dict.fromkeys(value))
                if key == 'output_folder':
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError('Choose a library folder.')
                    value = self._portable_path(value)
                updated[key] = value
        # Bound data written by the UI bridge and reject non-JSON values.
        encoded = json.dumps(updated, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode('utf-8')) > 65536:
            raise ValueError('Settings are too large.')
        return self._update_settings(lambda data: data.update(updated))

    def default_output(self):
        """Remember an explicit destination, preserving the old local gallery."""
        remembered = self._resolve_app_path(self._settings_data().get('output_folder'))
        if remembered is not None:
            return str(remembered)
        legacy = self.data_dir / 'sorted_output'
        if legacy.is_dir() and not legacy.is_symlink():
            return str(legacy)
        # Use a plain local path, rather than Windows' redirected OneDrive Desktop.
        return str(Path.home() / 'Pictures' / APP_NAME)

    def load_categories(self):
        if not self.categories_path.exists():
            categories = {}
            _atomic_json(self.categories_path, categories)
            return categories
        try:
            with self.categories_path.open(encoding="utf-8-sig") as f:
                categories = json.load(f)
            if not isinstance(categories, dict):
                raise ValueError("Expected an object mapping category names to descriptions.")
            for name, desc in categories.items():
                if sanitize_name(name) != name or not isinstance(desc, str):
                    raise ValueError(f"Invalid category or description: {name!r}")
            return categories
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read {self.categories_path}: {exc}. "
                             "The file has been preserved. Correct it or rename it to keep a backup.") from exc

    def save_categories(self, categories):
        with self._exclusive():
            self._write_categories(categories)

    def _write_categories(self, categories):
        """Caller holds _run_lock; use atomic replacement for category definitions."""
        updated = dict(categories)
        for name, desc in updated.items():
            if sanitize_name(name) != name or not isinstance(desc, str):
                raise ValueError("Invalid category name or description.")
        _atomic_json(self.categories_path, updated)
        self.categories = updated
        self._text_cache = None

    def add_category(self, raw_name, description=""):
        name = sanitize_name(raw_name)
        updated = dict(self.categories)
        updated[name] = description.strip() or name.replace("_", " ")
        self.save_categories(updated)
        return name

    def remove_category(self, cat_name):
        updated = dict(self.categories)
        updated.pop(cat_name, None)
        self.save_categories(updated)

    def _warn(self, message):
        if message not in self._run_warnings:
            self._run_warnings.append(message)
            self.logger.warning(message)

    def _legacy_load_model(self, device=None):
        requested = device or self.device_preference
        if requested not in ("auto", "cpu", "cuda"):
            raise ValueError("Device must be auto, cpu or cuda.")
        self.device_preference = requested
        try:
            import torch
            import open_clip
        except Exception as exc:
            raise RuntimeError("Could not import PyTorch/OpenCLIP. Run this app using your existing "
                               f"working virtual environment. Original error: {exc}") from exc
        self.torch = torch
        target = "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"
        if requested == "cuda" and target != "cuda":
            raise RuntimeError("CUDA was selected but is unavailable in this virtual environment. "
                               "Select Automatic or CPU, or repair the NVIDIA/PyTorch installation.")
        if target == "cuda":
            self._park_caption_model()
        if self.model is not None:
            if target != self.device:
                try:
                    self.model.to(target)
                    self.device = target
                    self._text_cache = None
                except RuntimeError:
                    if requested != "auto":
                        raise
                    self._use_cpu("Could not activate CUDA; continuing on CPU.")
            return
        try:
            try:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained, device=target)
            except RuntimeError as exc:
                if target != "cuda" or requested != "auto":
                    raise
                self._warn(f"CUDA model initialization failed; trying CPU ({exc}).")
                target = "cpu"
                torch.cuda.empty_cache()
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained, device="cpu")
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            self.model.eval()
            self.device = target
            self._embedding_dim = getattr(getattr(self.model, "visual", None), "output_dim", None)
            self.logger.info("Loaded %s/%s on %s", self.model_name, self.pretrained, self.device)
        except Exception as exc:
            self.model = self.preprocess = self.tokenizer = None
            raise RuntimeError(
                "Could not load the OpenCLIP model. The first use needs its pretrained weights "
                "already cached, or an internet connection to download them. Subsequent use is local. "
                f"Details: {exc}"
            ) from exc

    def _use_cpu(self, reason):
        self.model.to("cpu")
        self.device = "cpu"
        self._text_cache = None
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        self._warn(reason)

    def _amp_context(self):
        if self.device != "cuda":
            return nullcontext()
        if hasattr(self.torch, "autocast"):
            return self.torch.autocast(device_type="cuda", dtype=self.torch.float16)
        return self.torch.cuda.amp.autocast()

    def _inference_context(self):
        return (self.torch.inference_mode() if hasattr(self.torch, "inference_mode")
                else self.torch.no_grad())

    @staticmethod
    def _is_oom(exc):
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _encode_batch(self, tensors):
        with self._inference_context(), self._amp_context():
            batch = self.torch.stack(tensors).to(self.device)
            features = self.model.encode_image(batch).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return features.cpu().numpy().astype(np.float32, copy=False)

    def _encode_adaptive(self, tensors, event):
        arrays, offset = [], 0
        size = min(self.batch_size, len(tensors))
        while offset < len(tensors):
            _cancelled(event)
            chunk = tensors[offset:offset + size]
            try:
                array = self._encode_batch(chunk)
            except RuntimeError as exc:
                if not self._is_oom(exc) or self.device != "cuda":
                    raise
                # Drop traceback references to the failed GPU batch before retrying.
                exc.__traceback__ = None
                if self.torch is not None:
                    self.torch.cuda.empty_cache()
                if len(chunk) > 1:
                    size = max(1, len(chunk) // 2)
                    self.batch_size = size
                    self._warn(f"GPU memory was full; reduced batch size to {size}.")
                else:
                    self._use_cpu("A single image did not fit in GPU memory; continuing on CPU.")
                    size = 1
                continue
            array = np.asarray(array, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(chunk) or not np.isfinite(array).all():
                raise RuntimeError("The image model returned invalid embeddings.")
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            if (norms <= 1e-12).any():
                raise RuntimeError("The image model returned an empty embedding.")
            arrays.append(array / norms)
            offset += len(chunk)
        return np.concatenate(arrays, axis=0)

    def get_text_embeddings(self):
        names = list(self.categories)
        if not names:
            return [], np.empty((0, self._embedding_dim or 0), dtype=np.float32)
        key = tuple(self.categories.items())
        if self._text_cache is not None and self._text_cache[0] == key:
            return names, self._text_cache[1]
        self.load_model(self.device_preference)
        prompts = [f"a photo of {description}" for description in self.categories.values()]
        vectors = []
        for start in range(0, len(prompts), 32):
            try:
                with self._inference_context(), self._amp_context():
                    tokens = self.tokenizer(prompts[start:start + 32]).to(self.device)
                    feat = self.model.encode_text(tokens).float()
                    feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    vectors.append(feat.cpu().numpy())
            except RuntimeError as exc:
                if self.device != "cuda" or not self._is_oom(exc):
                    raise
                exc.__traceback__ = None
                self._use_cpu("GPU memory was full while encoding categories; continuing on CPU.")
                # Keep CPU selected for this retry, rather than immediately reactivating CUDA.
                saved = self.device_preference
                self.device_preference = "cpu"
                try:
                    return self.get_text_embeddings()
                finally:
                    self.device_preference = saved
        matrix = np.concatenate(vectors).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise RuntimeError("The text model returned invalid embeddings.")
        self._embedding_dim = matrix.shape[1]
        self._text_cache = key, matrix
        return names, matrix

    @staticmethod
    def get_file_md5(filepath):
        """Legacy helper retained; the persistent index uses SHA-256."""
        h = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def get_file_hash(filepath, cancel_event=None):
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                _cancelled(cancel_event)
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _fingerprint(path):
        s = Path(path).stat()
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _prepare_image(self, path):
        with open_rgb(path) as image:
            return self.preprocess(image)

    def get_image_embedding(self, filepath):
        self.load_model()
        return self._encode_adaptive([self._prepare_image(filepath)], None)[0]

    def _cached_embedding(self, db, file_hash):
        row = db.execute("SELECT dimension,vector FROM embeddings WHERE model_key=? AND file_hash=?",
                         (self.model_key, file_hash)).fetchone()
        if row is None:
            return None
        try:
            dim, data = row
            array = np.frombuffer(data, dtype="<f4").copy()
            if (array.size != dim or dim < 1 or not np.isfinite(array).all()
                    or (self._embedding_dim and dim != self._embedding_dim)):
                raise ValueError("invalid vector")
            norm = float(np.linalg.norm(array))
            if not 0.95 <= norm <= 1.05:
                raise ValueError("invalid vector length")
            return array / norm
        except (TypeError, ValueError):
            self._warn("An invalid cached embedding was ignored and will be recalculated.")
            return None

    def _save_embedding(self, db, file_hash, embedding):
        array = np.asarray(embedding, dtype="<f4")
        db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?)",
                   (self.model_key, file_hash, array.size, array.tobytes()))
        db.commit()
        if getattr(self, '_learned_vectors_cache', None) is not None and db.execute(
                'SELECT 1 FROM category_examples WHERE model_key=? AND file_hash=? LIMIT 1',
                (self.model_key, file_hash)).fetchone():
            # A confirmed photo may have been moved before it was first indexed.
            self._learned_vectors_cache = None

    @staticmethod
    def discover_images(folder, output_folder=None, recursive=True, cancel_event=None, report=None):
        root = Path(folder).expanduser().resolve()
        output = Path(output_folder).expanduser().resolve() if output_folder else None
        if not root.is_dir():
            raise ValueError(f"Input folder does not exist: {root}")
        if output is not None and _inside(root, output):
            raise ValueError("The input folder must not equal or be inside the output folder.")
        skipped = {"venv", ".venv", ".git", "__pycache__"}
        paths = []
        report = {} if report is None else report
        report.setdefault('unsupported_skipped', 0)
        report.setdefault('unsupported_files', [])
        report.setdefault('symlinks_skipped', 0)
        def on_error(error):
            raise OSError(f"Cannot read input directory: {error}")
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=on_error):
            _cancelled(cancel_event)
            dirs[:] = sorted(d for d in dirs if d not in skipped
                             and not (Path(directory) / d).is_symlink()
                             and not (output is not None and _inside(Path(directory) / d, output)))
            for name in sorted(files):
                p = Path(directory) / name
                if p.is_symlink():
                    report['symlinks_skipped'] += 1
                elif p.suffix.lower() in VALID_EXTENSIONS and p.is_file():
                    paths.append(str(p))
                    if len(paths) > MAX_SCAN_IMAGES:
                        raise ValueError(f'This selection contains more than {MAX_SCAN_IMAGES:,} supported images. '
                                         'Select a smaller folder or batch; no images have been copied.')
                else:
                    report['unsupported_skipped'] += 1
                    if len(report['unsupported_files']) < 50:
                        report['unsupported_files'].append(str(p))
            if not recursive:
                break
        return paths

    @staticmethod
    def validate_paths(input_paths, output_folder, source_roots=None):
        if not str(output_folder).strip():
            raise ValueError("Choose an output folder.")
        original = Path(output_folder).expanduser().absolute()
        if original.is_symlink():
            raise ValueError("Choose a real output folder, not a symbolic link.")
        output = original.resolve()
        if output.exists() and not output.is_dir():
            raise ValueError("The output path must be a folder.")
        for root in source_roots or []:
            if _inside(root, output):
                raise ValueError("The input folder must not equal or be inside the output folder.")
        for path in input_paths:
            if _inside(path, output):
                raise ValueError("An input image is inside the output folder. Choose separate input/output locations.")
        return output

    @staticmethod
    def _output_key(output):
        return os.path.normcase(str(Path(output).resolve()))

    @staticmethod
    def _subdirectory(output, parts):
        root = Path(output).resolve()
        current = root
        for part in parts:
            if not part or part in (".", "..") or any(c in part for c in '/\\:'):
                raise ValueError("Unsafe output path.")
            current = current / part
            if current.is_symlink() or not _inside(current, root):
                raise ValueError("An output subfolder is a symbolic link or leaves the output folder.")
        return current

    def _existing_output(self, db, output, file_hash, event, hasher=None):
        key = self._output_key(output)
        canonical = db.execute('SELECT relative_path FROM outputs WHERE output_root=? AND file_hash=?',
                               (key, file_hash)).fetchone()
        candidates = ([canonical[0]] if canonical else []) + [r[0] for r in db.execute(
            'SELECT relative_path FROM output_files WHERE output_root=? AND file_hash=?', (key, file_hash))]
        for relative in dict.fromkeys(candidates):
            if any(part.startswith('.') for part in Path(relative).parts):
                continue
            destination = self._safe_tracked_path(output, relative)
            if destination is None:
                continue
            try:
                current = hasher(destination) if hasher else self.get_file_hash(destination, event)
                if current == file_hash:
                    if canonical is None or canonical[0] != relative:
                        db.execute('INSERT OR REPLACE INTO outputs VALUES(?,?,?)', (key, file_hash, relative))
                        db.commit()
                    return destination
            except OSError:
                continue
        return None

    def _record_output(self, db, output, file_hash, destination, canonical=True):
        rel = Path(destination).resolve().relative_to(Path(output).resolve()).as_posix()
        key = self._output_key(output)
        if canonical:
            db.execute("INSERT OR REPLACE INTO outputs VALUES (?,?,?)", (key, file_hash, rel))
        db.execute("INSERT OR REPLACE INTO output_files VALUES (?,?,?)", (key, rel, file_hash))
        db.commit()
        try:
            self._record_media_info(db, output, file_hash, destination)
        except (OSError, ValueError, sqlite3.DatabaseError) as exc:
            self._warn(f'Photo saved; its date/details could not be read: {Path(destination).name}: {exc}')

    @staticmethod
    def _unique_dest_path(directory, filename):
        stem, ext = os.path.splitext(Path(filename).name)
        candidate = Path(directory) / f"{stem}{ext}"
        counter = 1
        while candidate.exists() or candidate.is_symlink():
            candidate = Path(directory) / f"{stem}_{counter}{ext}"
            counter += 1
        return str(candidate)

    def _copy_verified(self, source, directory, file_hash, event=None, filename=None):
        """Stage a complete copy, verify its bytes, then claim a collision-free name."""
        source = Path(source)
        filename = source.name if filename is None else str(filename)
        if not filename or Path(filename).name != filename or any(c in filename for c in '/\\:'):
            raise ValueError('A copy destination must be a plain filename.')
        directory = Path(directory)
        _retry_io(lambda: directory.mkdir(parents=True, exist_ok=True), event)
        temporary, claimed = None, None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=".sorter-copy-", suffix=".tmp",
                                             delete=False) as dest:
                temporary = Path(dest.name)
                h = hashlib.sha256()
                with open(source, "rb") as src:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        _cancelled(event)
                        dest.write(chunk)
                        h.update(chunk)
                dest.flush()
                os.fsync(dest.fileno())
            if h.hexdigest() != file_hash:
                raise OSError("The source image changed while scanning. Please scan it again.")
            _retry_io(lambda: shutil.copystat(source, temporary), event)
            # Managed copies remain editable even when an original is read-only.
            temporary.chmod(temporary.stat().st_mode | stat.S_IWRITE)
            _cancelled(event)
            while True:
                _cancelled(event)
                candidate = Path(self._unique_dest_path(directory, filename))
                try:
                    def claim():
                        with candidate.open("xb"):
                            pass
                    _retry_io(claim, event)
                    claimed = candidate
                    break
                except FileExistsError:
                    continue
            _retry_io(lambda: os.replace(temporary, claimed), event)
            result, claimed = claimed, None
            return result
        finally:
            if temporary is not None:
                _remove_own_temporary(temporary)
            if claimed is not None:
                _remove_own_temporary(claimed)

    def _move_managed_copy(self, db, output, source, directory, digest, event=None, filename=None):
        """Move only a managed output copy, retaining a verified file across failures.

        Register the new copy before retiring the old one. If retiring fails, remove
        only the new copy from this operation when it can still be verified, leaving
        the existing image in its original album for a safe retry.
        """
        output, source, directory = Path(output).resolve(), Path(source), Path(directory)
        if source.is_symlink() or not _inside(source, output) or not _inside(directory, output):
            raise ValueError('Only copies inside the selected photo library can be moved.')
        self._subdirectory(output, list(source.absolute().relative_to(output).parent.parts))
        self._subdirectory(output, list(directory.absolute().relative_to(output).parts))
        before = self._fingerprint(source)
        destination = self._copy_verified(source, directory, digest, event, filename=filename)
        self._record_output(db, output, digest, destination, canonical=False)
        try:
            if self._fingerprint(source) != before:
                raise OSError('The output image changed during the move; refresh and retry.')
            _retry_io(lambda: source.unlink(), event)
        except (OSError, ScanCancelled):
            # Roll back only the exact destination created by this call. Never
            # remove a user-edited file and never change an input original.
            try:
                if destination.is_file() and not destination.is_symlink() and self.get_file_hash(destination) == digest:
                    _retry_io(lambda: destination.unlink())
                    relative = destination.resolve().relative_to(output).as_posix()
                    db.execute('DELETE FROM output_files WHERE output_root=? AND relative_path=?',
                               (self._output_key(output), relative))
                    db.commit()
            except (OSError, sqlite3.DatabaseError):
                self._warn(f'A verified extra output copy was retained after an interrupted move: {destination}')
            raise
        self._move_tracking(db, output, source, destination, digest)
        return destination

    def _cluster_labels(self, embeddings, threshold):
        count = len(embeddings)
        if count < 2:
            return np.arange(count)
        if count > MAX_CLUSTER_IMAGES:
            self._warn(f"Clustering skipped for {count} new unclassified images (limit "
                       f"{MAX_CLUSTER_IMAGES}). They are safely copied directly into Others. "
                       "Scan smaller selections to create clusters.")
            return np.arange(count)
        try:
            from sklearn.cluster import AgglomerativeClustering
            kwargs = dict(n_clusters=None, distance_threshold=threshold, linkage="average")
            try:
                clusterer = AgglomerativeClustering(metric="cosine", **kwargs)
            except TypeError:  # scikit-learn before 1.2 called this argument affinity.
                clusterer = AgglomerativeClustering(affinity="cosine", **kwargs)
            return clusterer.fit_predict(np.asarray(embeddings, dtype=np.float32))
        except (ImportError, ValueError, MemoryError, RuntimeError) as exc:
            self._warn(f"Clustering was unavailable; images will remain in Others. Details: {exc}")
            return np.arange(count)

    @staticmethod
    def clustering_options(settings=None, threshold=0.35):
        """Validate settings supplied by the UI or direct Python callers."""
        settings = {} if settings is None else settings
        mode = settings.get('mode', 'hybrid')
        distance = float(settings.get('distance', threshold))
        weight = float(settings.get('weight', 0.60))
        if mode not in ('hybrid', 'semantic', 'visual'):
            raise ValueError('Choose Hybrid, Semantic or Visual clustering.')
        if not np.isfinite(distance) or not 0.05 <= distance <= 0.95:
            raise ValueError('Clustering distance must be between 0.05 and 0.95.')
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('Semantic weight must be between 0 and 1.')
        return dict(mode=mode, distance=distance, weight=weight,
                    refine=bool(settings.get('refine', True)),
                    naming=bool(settings.get('naming', True)),
                    include_existing=bool(settings.get('include_existing', True)))

    def _base_concept_embeddings(self, event=None):
        """Encode two descriptions per concept once; cache by model and vocabulary."""
        prompts = [p for label, hint in SEMANTIC_CONCEPTS for p in
                   (f'a photo of {label.lower()}', f'a photograph showing {hint}')]
        identity = hashlib.sha256((self.model_key + '|concept-v1|' +
                                   '\n'.join(prompts)).encode()).hexdigest()
        names = [label for label, _ in SEMANTIC_CONCEPTS]
        if self._concept_cache is not None and self._concept_cache[0] == identity:
            return names, self._concept_cache[1]
        with self._connect() as db:
            row = db.execute('SELECT rows,dimension,vector FROM semantic_vectors WHERE cache_key=?',
                             (identity,)).fetchone()
        if row:
            try:
                rows, dim, blob = row
                matrix = np.frombuffer(blob, dtype='<f4').reshape(rows, dim).copy()
                if (rows != len(names) or dim < 1 or not np.isfinite(matrix).all()
                        or (self._embedding_dim and dim != self._embedding_dim)
                        or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=.01)):
                    raise ValueError('Invalid cached concept embeddings')
                self._concept_cache = identity, matrix
                return names, matrix
            except (ValueError, TypeError):
                self._warn('Invalid cached semantic vocabulary; rebuilding it.')
        if self.model is None:
            self.load_model()
        vectors, offset, size = [], 0, 16
        while offset < len(prompts):
            _cancelled(event)
            chunk = prompts[offset:offset + size]
            try:
                with self._inference_context(), self._amp_context():
                    tokens = self.tokenizer(chunk).to(self.device)
                    features = self.model.encode_text(tokens).float()
                    features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    vectors.append(features.cpu().numpy().astype(np.float32))
            except RuntimeError as exc:
                if self.device != 'cuda' or not self._is_oom(exc):
                    raise
                exc.__traceback__ = None
                self.torch.cuda.empty_cache()
                if size > 1:
                    size = max(1, size // 2)
                else:
                    self._use_cpu('GPU memory full during semantic text encoding; using CPU.')
                continue
            offset += len(chunk)
        matrix = np.concatenate(vectors).reshape(len(names), 2, -1).mean(axis=1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(matrix).all() or (norms <= 1e-12).any():
            raise RuntimeError('The model returned invalid concept embeddings.')
        matrix = np.asarray(matrix / norms, dtype='<f4')
        _cancelled(event)
        with self._connect() as db:
            db.execute('INSERT OR REPLACE INTO semantic_vectors VALUES (?,?,?,?)',
                       (identity, *matrix.shape, matrix.tobytes()))
        self._concept_cache = identity, matrix
        return names, matrix

    @staticmethod
    def _semantic_fingerprints(images, concepts):
        """Sparse relative concept evidence, not raw CLIP scores or probabilities.

        Suppress background/generic weak matches and avoid nearly uniform vectors
        making every pair look similar. Reliability controls the semantic weight.
        """
        raw = np.asarray(images @ concepts.T, dtype=np.float32)
        best = raw.max(axis=1)
        median = np.median(raw, axis=1)
        reliability = (np.clip((best - .20) / .06, 0, 1) *
                       np.clip((best - median - .025) / .055, 0, 1)).astype(np.float32)
        k = min(5, raw.shape[1])
        top = np.argpartition(raw, -k, axis=1)[:, -k:]
        row = np.arange(len(raw))[:, None]
        selected = raw[row, top]
        # Exponentiate only strong concepts within .065 of the winner. Closely
        # related concepts can share evidence; generic tails are discarded.
        weights = np.exp((selected - best[:, None]) / .022)
        weights *= (selected >= np.maximum(median[:, None] + .025, best[:, None] - .065))
        fp = np.zeros_like(raw)
        fp[row, top] = weights
        norm = np.linalg.norm(fp, axis=1, keepdims=True)
        fp /= np.maximum(norm, 1e-12)
        return raw, fp, reliability

    @staticmethod
    def _refine_clusters(labels, similarity, cutoff, event=None):
        """One conservative pass, using the original established groups only."""
        labels = np.asarray(labels, dtype=int).copy()
        groups = {int(k): np.flatnonzero(labels == k) for k in np.unique(labels)}
        established = {k: v for k, v in groups.items() if len(v) >= 2}
        if not established:
            return labels, 0
        attached = 0
        for indices in groups.values():
            _cancelled(event)
            if len(indices) != 1:
                continue
            i = indices[0]
            scored = sorted(((float(similarity[i, v].mean()), float(similarity[i, v].max()), k)
                             for k, v in established.items()), reverse=True)
            mean, nearest, target = scored[0]
            margin = mean - scored[1][0] if len(scored) > 1 else 1.0
            if mean >= cutoff - .045 and nearest >= cutoff and margin >= .035:
                labels[i] = target
                attached += 1
        return labels, attached

    def _hybrid_plan(self, embeddings, settings, event=None):
        """Average-linkage hybrid grouping with one full float32 pairwise matrix.

        5,000 images use 100 MB for our matrix. Scikit-learn/SciPy need additional
        temporary memory; all source image pixels are released before this step.
        """
        _cancelled(event)
        images = np.asarray(embeddings, dtype=np.float32)
        if images.ndim != 2 or not np.isfinite(images).all():
            raise ValueError('Invalid image embeddings for clustering.')
        count = len(images)
        if count > MAX_CLUSTER_IMAGES:
            raise ValueError(f'Reclustering is limited to {MAX_CLUSTER_IMAGES:,} images.')
        if count < 2:
            return np.arange(count), {}, 0
        norms = np.linalg.norm(images, axis=1, keepdims=True)
        if (norms <= 1e-12).any():
            raise ValueError('Empty image embedding.')
        images = images / norms
        names, raw, reliability, fp = [], None, None, None
        if settings['mode'] != 'visual' or settings['naming']:
            try:
                names, concepts = self._concept_embeddings(event)
                if concepts.shape[1] != images.shape[1]:
                    raise ValueError('Concept and image embedding dimensions differ.')
                raw, fp, reliability = self._semantic_fingerprints(images, concepts)
            except (RuntimeError, ValueError, OSError, ImportError, MemoryError) as exc:
                self._warn(f'Semantic evidence unavailable; using visual clustering: {exc}')
                names, raw, reliability, fp = [], None, None, None
        matrix = np.empty((count, count), dtype=np.float32)
        # Compute bounded row blocks instead of retaining several N x N arrays.
        for start in range(0, count, 256):
            _cancelled(event)
            end = min(start + 256, count)
            block = images[start:end] @ images.T
            np.clip(block, -1, 1, out=block)
            if fp is not None and settings['mode'] != 'visual':
                strength = 1.0 if settings['mode'] == 'semantic' else settings['weight']
                weight = np.minimum(reliability[start:end, None], reliability[None, :])
                weight *= strength
                if settings['mode'] == 'hybrid':
                    weight[block < .30] = 0
                semantic = fp[start:end] @ fp.T
                np.clip(semantic, 0, 1, out=semantic)
                semantic -= block
                semantic *= weight
                block += semantic
                del semantic, weight
            matrix[start:end] = block
        del block
        # Transform in place; the same allocation is reused for refinement later.
        np.subtract(1.0, matrix, out=matrix)
        np.clip(matrix, 0, 2, out=matrix)
        for start in range(0, count, 256):
            end = min(start + 256, count)
            for other in range(start, count, 256):
                stop = min(other + 256, count)
                sym = (matrix[start:end, other:stop] + matrix[other:stop, start:end].T) * .5
                matrix[start:end, other:stop] = sym
                matrix[other:stop, start:end] = sym.T
        np.fill_diagonal(matrix, 0)
        _cancelled(event)
        from sklearn.cluster import AgglomerativeClustering
        kwargs = dict(n_clusters=None, distance_threshold=settings['distance'], linkage='average')
        try:
            clusterer = AgglomerativeClustering(metric='precomputed', **kwargs)
        except TypeError:
            clusterer = AgglomerativeClustering(affinity='precomputed', **kwargs)
        labels = clusterer.fit_predict(matrix)
        _cancelled(event)
        attached = 0
        if settings['refine']:
            np.subtract(1.0, matrix, out=matrix)
            labels, attached = self._refine_clusters(labels, matrix, 1 - settings['distance'], event)
        del matrix
        suggestions = {}
        if settings['naming'] and raw is not None:
            for label in np.unique(labels):
                idx = np.flatnonzero(labels == label)
                if len(idx) < 2:
                    continue
                suggestions[int(label)] = self._rank_cluster_names(raw[idx], reliability[idx], names)
        return labels, suggestions, attached

    @staticmethod
    def _rank_cluster_names(raw, reliability, names):
        """Rank known concepts; scores describe similarity, never calibrated accuracy."""
        mean = np.asarray(raw, dtype=np.float32).mean(axis=0)
        background = float(np.median(mean))
        reliable = float(np.mean(reliability))
        result = []
        for index in np.argsort(-mean, kind='stable')[:3]:
            score = float(mean[index])
            coverage = float(np.mean(raw[:, index] >= .20))
            if score >= .22 and score - background >= .035 and coverage >= .75 and reliable >= .30:
                level = 'strong'
            elif score >= .20 and score - background >= .025 and coverage >= .50 and reliable >= .15:
                level = 'possible'
            else:
                level = 'low'
            result.append(dict(name=str(names[index]), score=round(score, 4), level=level))
        return result

    def _refresh_cluster_names(self, db, output, event=None, progress=None, known_vectors=None):
        """Name the photos actually present, independently of planned file moves."""
        groups = {k: v for k, v in self.get_discovered_clusters(output).items()
                  if re.fullmatch(r'cluster_\d+', k) and len(v) >= 2}
        report = dict(clusters_named=0, naming_errors=[], cancelled=False)
        if not groups:
            return report
        total = sum(len(v) for v in groups.values())
        if total > MAX_CLUSTER_IMAGES:
            report['naming_errors'].append(dict(path=str(output), error='Name refresh is limited to 5,000 discovery photos.'))
            return report
        names, concepts = self._concept_embeddings(event)
        known_vectors = known_vectors or {}
        processed = 0
        for group, paths in groups.items():
            _cancelled(event)
            before = self._group_signature(paths)
            vectors = []
            try:
                for path in paths:
                    _cancelled(event)
                    stamp = self._fingerprint(path)
                    known = known_vectors.get(str(Path(path).resolve()))
                    if known is not None and known[1] == stamp:
                        vector = known[0]
                    else:
                        digest = self.get_file_hash(path, event)
                        vector = self._cached_embedding(db, digest)
                        if vector is None:
                            if self.model is None:
                                self.load_model()
                            vector = self._encode_adaptive([self._prepare_image(path)], event)[0]
                            self._save_embedding(db, digest, vector)
                        if self._fingerprint(path) != stamp:
                            raise OSError('A photo changed while preparing its suggestion. Refresh again.')
                    vectors.append(vector)
                    processed += 1
                    if progress:
                        progress(processed, total, 'Finding names for discoveries')
                matrix = np.asarray(vectors, dtype=np.float32)
                if matrix.shape[1] != concepts.shape[1]:
                    raise ValueError('Concept and photo embeddings have different sizes.')
                matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
                raw, _, reliability = self._semantic_fingerprints(matrix, concepts)
                suggestions = self._rank_cluster_names(raw, reliability, names)
                current = self.get_category_images(output / 'Others', group)
                signature = self._group_signature(current)
                if before is None or signature != before or set(current) != set(paths):
                    raise OSError('Discovery contents changed during name refresh; refresh again.')
                db.execute('INSERT OR REPLACE INTO cluster_names VALUES (?,?,?,?)',
                           (self._output_key(output), group, signature, json.dumps(suggestions)))
                db.commit()
                report['clusters_named'] += 1
            except ScanCancelled:
                raise
            except (OSError, ValueError, RuntimeError, sqlite3.DatabaseError) as exc:
                report['naming_errors'].append(dict(path=group, error=str(exc)))
        return report

    def refresh_cluster_suggestions(self, output_folder, cancel_event=None, progress_callback=None):
        """Refresh suggested names without moving files or regrouping photos."""
        output = self.validate_paths([], output_folder)
        with self._exclusive(), self._connect() as db:
            self._run_warnings = []
            try:
                report = self._refresh_cluster_names(db, output, cancel_event, progress_callback)
            except ScanCancelled:
                report = dict(clusters_named=0, naming_errors=[], cancelled=True)
            report['warnings'] = list(self._run_warnings)
            return report

    @staticmethod
    def _group_signature(paths):
        """Invalidate suggestions when membership or a member file changes."""
        rows = []
        for path in sorted(map(str, paths)):
            try:
                p = Path(path); s = p.stat()
                rows.append((p.name, s.st_size, s.st_mtime_ns))
            except OSError:
                return None
        return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()

    def get_cluster_suggestions(self, output_folder, groups=None):
        groups = self.get_discovered_clusters(output_folder) if groups is None else groups
        result = {}
        with self._connect() as db:
            rows = db.execute('SELECT group_name,signature,suggestions FROM cluster_names WHERE output_root=?',
                              (self._output_key(output_folder),)).fetchall()
        for name, signature, data in rows:
            if name in groups and signature == self._group_signature(groups[name]):
                try:
                    value = json.loads(data)
                    if isinstance(value, list) and all(isinstance(v, dict) and isinstance(v.get('name'), str)
                                                       for v in value):
                        result[name] = value
                except (ValueError, TypeError):
                    pass
        return result

    def _relocate_other(self, db, output, item, target, event=None):
        """Copy/verify, record, then unlink ONLY the old output copy.

        On failure/cancellation the source stays, or a verified copy stays. Existing
        canonical tracking for a different identical file is not overwritten.
        """
        _cancelled(event)
        p = Path(item['path'])
        root = self._subdirectory(output, ['Others'])
        directory = self._subdirectory(output, ['Others'] + ([target] if target else []))
        if p.is_symlink() or not _inside(p, root) or (
                p.parent != root and not (p.parent.parent == root and re.fullmatch(r'cluster_\d+', p.parent.name))):
            raise ValueError('Only direct Others images or numbered-cluster copies can be regrouped.')
        if p.parent != root:
            self._subdirectory(output, ['Others', p.parent.name])
        if self._fingerprint(p) != item['fingerprint']:
            raise OSError('Image changed while regrouping; refresh and retry.')
        if p.parent == directory:
            return str(p), False
        destination = self._move_managed_copy(db, output, p, directory, item['hash'], event)
        self.logger.info('Regrouped output copy %s -> %s', p, destination)
        return str(destination), True

    def _regroup_others(self, output, settings, event=None, progress=None, new_paths=None):
        """Internal routine; caller holds _run_lock. No named category is touched."""
        _cancelled(event)
        groups = self.get_discovered_clusters(output)
        all_paths = [(str(Path(p).absolute()), group) for group, paths in groups.items() for p in paths]
        if new_paths is not None and not settings['include_existing']:
            new_set = {str(Path(p).resolve()) for p in new_paths}
            all_paths = [(p, g) for p, g in all_paths if p in new_set]
        report = dict(cluster_images=len(all_paths), cluster_cache_hits=0, cluster_embeddings_computed=0,
                      clusters_created=0, clusters_refined=0, regrouped=0, cluster_errors=[],
                      clustering_mode=settings['mode'])
        def status(done, total, message):
            if progress:
                progress(done, total, message)
        if not all_paths:
            return report
        if len(all_paths) > MAX_CLUSTER_IMAGES:
            self._warn(f'Regrouping skipped: {len(all_paths)} images exceeds the {MAX_CLUSTER_IMAGES} image limit. '
                       'Existing groups are preserved and new unclassified images remain in Others.')
            report['clustering_skipped'] = True
            return report
        status(0, len(all_paths), 'Reading cached embeddings for Others')
        items = []
        with self._connect() as db:
            offset = 0
            while offset < len(all_paths):
                chunk = all_paths[offset:offset + max(1, self.batch_size)]
                offset += len(chunk)
                _cancelled(event)
                pending, tensors, batch_items = [], [], []
                for path, group in chunk:
                    _cancelled(event)
                    try:
                        p = Path(path)
                        if p.is_symlink() or not p.is_file():
                            raise OSError('Not a regular output image.')
                        fingerprint = self._fingerprint(p)
                        digest = self.get_file_hash(p, event)
                        if self._fingerprint(p) != fingerprint:
                            raise OSError('Image changed while reading.')
                        item = dict(path=path, group=group, hash=digest, fingerprint=fingerprint,
                                    embedding=self._cached_embedding(db, digest))
                        if item['embedding'] is None:
                            if self.model is None:
                                self.load_model()
                            tensor = self._prepare_image(p)
                            if self._fingerprint(p) != fingerprint:
                                raise OSError('Image changed while decoding.')
                            pending.append(item); tensors.append(tensor)
                        else:
                            report['cluster_cache_hits'] += 1
                        batch_items.append(item)
                    except (OSError, ValueError) as exc:
                        report['cluster_errors'].append(dict(path=path, error=str(exc)))
                if tensors:
                    for item, vector in zip(pending, self._encode_adaptive(tensors, event)):
                        item['embedding'] = vector
                        self._save_embedding(db, item['hash'], vector)
                        report['cluster_embeddings_computed'] += 1
                items.extend(batch_items)
                status(offset, len(all_paths), 'Reading Others embeddings')
            if len(items) < 2:
                return report
            status(len(items), len(all_paths), 'Comparing visual and semantic evidence')
            labels, suggestions, attached = self._hybrid_plan([i['embedding'] for i in items], settings, event)
            report['clusters_refined'] = int(attached)
            _cancelled(event)
            # Match new groups to old IDs by largest membership overlap. Allocate
            # fresh IDs for splits/new groups, without touching unrelated folders.
            memberships = {int(k): np.flatnonzero(labels == k) for k in np.unique(labels)}
            memberships = {k: v for k, v in memberships.items() if len(v) >= 2}
            used = {int(p.name.split('_')[1]) for p in (output / 'Others').iterdir()
                    if re.fullmatch(r'cluster_\d+', p.name)}
            next_id = max(used, default=0) + 1
            names, claimed = {}, set()
            overlaps = []
            for label, indices in memberships.items():
                for old_group in {items[i]['group'] for i in indices}:
                    if re.fullmatch(r'cluster_\d+', old_group):
                        overlaps.append((sum(items[i]['group'] == old_group for i in indices), label, old_group))
            for _, label, old_group in sorted(overlaps, key=lambda x: (-x[0], x[1], x[2])):
                if label not in names and old_group not in claimed:
                    names[label] = old_group; claimed.add(old_group)
            for label in sorted(memberships):
                if label not in names:
                    names[label] = f'cluster_{next_id}'; next_id += 1
                    report['clusters_created'] += 1
            placed = {}
            known_vectors = {str(Path(item['path']).resolve()): (item['embedding'], item['fingerprint'])
                             for item in items}
            # Avoid showing incorrect suggestions after a partial cancellation.
            # Old metadata is membership-validated; new metadata is committed only
            # after all moves finish. No directory is recursively deleted.
            for n, (item, label) in enumerate(zip(items, labels), 1):
                _cancelled(event)
                target = names.get(int(label))
                try:
                    path, moved = self._relocate_other(db, output, item, target, event)
                    placed.setdefault(int(label), []).append(path)
                    known_vectors[str(Path(path).resolve())] = (item['embedding'], self._fingerprint(path))
                    report['regrouped'] += int(moved)
                except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                    report['cluster_errors'].append(dict(path=item['path'], error=str(exc)))
                    self.logger.warning('Could not regroup %s: %s', item['path'], exc)
                status(n, len(items), 'Updating Others folders safely')
            # Only remove empty, recognized cluster directories.
            for old in groups:
                if re.fullmatch(r'cluster_\d+', old):
                    try:
                        self._subdirectory(output, ['Others', old]).rmdir()
                    except OSError:
                        pass
            if settings['naming']:
                try:
                    naming = self._refresh_cluster_names(db, output, event, progress, known_vectors)
                    report['clusters_named'] = naming['clusters_named']
                    report['naming_errors'] = naming['naming_errors']
                except ScanCancelled:
                    raise
                except (OSError, RuntimeError, ValueError, ImportError, MemoryError) as exc:
                    self._warn(f'Photos are grouped; category names could not refresh: {exc}')
            else:
                db.execute('DELETE FROM cluster_names WHERE output_root=?', (self._output_key(output),))
            if report['cluster_errors']:
                self._warn(f"{len(report['cluster_errors'])} discovery photo(s) could not be moved. "
                           "Completed copies are safe. Close other apps using the photos and retry; "
                           "for repeated access errors, choose a local folder outside OneDrive.")
        return report

    def recluster_others(self, output_folder, settings=None, progress_callback=None, cancel_event=None, device=None, batch_size=None):
        """Regroup existing Others using the current model/cache. Main categories untouched."""
        options = self.clustering_options(settings)
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError('An operation is already running.')
        self._run_warnings = []
        started = time.monotonic()
        try:
            output = self.validate_paths([], output_folder)
            if batch_size is not None:
                if not 1 <= int(batch_size) <= 128:
                    raise ValueError('Batch size must be between 1 and 128.')
                self.batch_size = int(batch_size)
            if device is not None:
                if device not in ('auto', 'cpu', 'cuda'):
                    raise ValueError('Invalid device.')
                self.device_preference = device
                # Cached-only grouping needs no image model load. If loaded,
                # honor the selected device for any missing vectors.
                if self.model is not None:
                    self.load_model(device)
            options['include_existing'] = True
            report = self._regroup_others(output, options, cancel_event, progress_callback)
            report['cancelled'] = False
            report['warnings'] = list(self._run_warnings)
            report['elapsed_seconds'] = round(time.monotonic() - started, 3)
            return report
        finally:
            self._run_lock.release()

    def merge_clusters(self, output_folder, source, target, cancel_event=None):
        """Manual merge of an entire discovered group into a numbered cluster."""
        if source == target or not re.fullmatch(r'cluster_\d+', target or ''):
            raise ValueError('Choose a different numbered target cluster.')
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError('An operation is already running.')
        try:
            output = self.validate_paths([], output_folder)
            groups = self.get_discovered_clusters(output)
            if source not in groups or target not in groups:
                raise ValueError('The selected group is no longer available.')
            moved = 0; errors = []; changes = []
            with self._connect() as db:
                try:
                    for path in groups[source]:
                        _cancelled(cancel_event)
                        try:
                            fingerprint = self._fingerprint(path)
                            digest = self.get_file_hash(path, cancel_event)
                            destination, done = self._relocate_other(db, output, dict(path=path, hash=digest,
                                                    fingerprint=fingerprint), target, cancel_event)
                            moved += int(done)
                            if done:
                                changes.append(dict(old_rel=Path(path).relative_to(output).as_posix(),
                                                    new_rel=Path(destination).relative_to(output).as_posix(), hash=digest))
                        except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                            errors.append(dict(path=path, error=str(exc)))
                finally:
                    if changes:
                        self._record_action(db, output, 'move', dict(moves=changes, restore_learning=False,
                                            label=f'Merge {len(changes)} discovery photo(s)'))
                        db.commit()
                if re.fullmatch(r'cluster_\d+', source):
                    try:
                        self._subdirectory(output, ['Others', source]).rmdir()
                    except OSError:
                        pass
            return dict(moved=moved, errors=errors)
        finally:
            self._run_lock.release()

    def process_images(self, input_paths, output_folder, confidence_threshold=0.25,
                       cluster_distance_threshold=0.35, progress_callback=None,
                       cancel_event=None, batch_size=None, source_roots=None,
                       skip_similar=False, device=None, cluster_settings=None,
                       family_enabled=True, face_threshold=FACE_THRESHOLD, discovery_report=None,
                       caption_settings=None):
        """Sort at most 5,000 supported inputs; defer extra exact copies for review.

        All originals remain untouched. A repeated source path is idempotent;
        another path containing the same bytes becomes a duplicate decision.
        Previously kept duplicates and manual output moves survive rescans.
        """
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError('A scan is already running.')
        started = time.monotonic()
        self._run_warnings = []
        discovery_report = discovery_report or {}
        stats = dict(total_scanned=0, processed=0, duplicates_skipped=0, duplicates_pending=0,
                     duplicate_choices_remembered=0, similar_skipped=0, near_excluded=0, unique_labeled=0,
                     main_sorted=0, others_count=0, already_sorted=0, family_sorted=0,
                     family_recognized=0, face_count=0, cache_hits=0, embeddings_computed=0,
                     failed=0, cancelled=False, elapsed_seconds=0.0, errors=[], skipped_unchanged=0,
                     unsupported_skipped=int(discovery_report.get('unsupported_skipped', 0)),
                     unsupported_files=list(discovery_report.get('unsupported_files', []))[:50],
                     symlinks_skipped=int(discovery_report.get('symlinks_skipped', 0)),
                     warnings=self._run_warnings, discovered_clusters={})
        output = None
        failed_paths = set()

        def progress(message):
            if progress_callback:
                try:
                    progress_callback(stats['processed'], stats['total_scanned'], message)
                except Exception:
                    self.logger.exception('Progress callback failed')

        def error(path, stage, exc):
            stats['errors'].append(dict(path=str(path), stage=stage, error=str(exc)))
            failed_paths.add(str(path))
            stats['failed'] = len(failed_paths)
            self.logger.warning('%s failed for %s: %s', stage, path, exc)

        try:
            if not np.isfinite(confidence_threshold) or not -1 <= confidence_threshold <= 1:
                raise ValueError('Category threshold must be between -1 and 1.')
            if not np.isfinite(face_threshold) or not .35 <= face_threshold <= .90:
                raise ValueError('Face threshold must be between 0.35 and 0.90.')
            if device is not None and device not in ('auto', 'cpu', 'cuda'):
                raise ValueError('Choose Automatic, CPU or CUDA.')
            options = self.clustering_options(cluster_settings, cluster_distance_threshold)
            if caption_settings is not None and not isinstance(caption_settings, dict):
                raise ValueError('Caption settings must be a dictionary.')
            captions = dict(enabled=True, automatic=True)
            captions.update(caption_settings or {})
            if any(type(captions[k]) is not bool for k in ('enabled', 'automatic')):
                raise ValueError('Caption switches must be true or false.')
            # Count eligible extensions before loading models or creating any output files.
            selected = list(dict.fromkeys(os.path.abspath(os.path.expanduser(str(p))) for p in input_paths))
            paths = []
            for path in selected:
                p = Path(path)
                if p.suffix.lower() not in VALID_EXTENSIONS:
                    stats['unsupported_skipped'] += 1
                    if len(stats['unsupported_files']) < 50:
                        stats['unsupported_files'].append(path)
                elif p.is_symlink():
                    stats['symlinks_skipped'] += 1
                else:
                    paths.append(path)
            if len(paths) > MAX_SCAN_IMAGES:
                raise ValueError(f'This selection contains {len(paths):,} supported images. '
                                 f'The limit is {MAX_SCAN_IMAGES:,} per scan; no images have been copied.')
            stats['total_scanned'] = len(paths)
            output = self.validate_paths(paths, output_folder, source_roots)
            if batch_size is not None:
                if not 1 <= int(batch_size) <= 128:
                    raise ValueError('Batch size must be between 1 and 128.')
                self.batch_size = int(batch_size)
            _cancelled(cancel_event)
            if skip_similar:
                self._warn('Automatic similarity skipping is disabled. '
                           'Use Review to choose Keep one / Keep both for exact or potential similar photos.')
            if not paths:
                self._warn('No supported images were selected; unsupported files were skipped.')
                return stats
            profiles = self._family_profiles() if family_enabled else []
            if profiles:
                progress('Loading face models')
                self._ensure_face_models(cancel_event)
            progress('Loading the image model')
            self.load_model(device)
            _cancelled(cancel_event)
            names, text_matrix = self.get_text_embeddings()
            names, text_matrix = self._text_sorted_names(names, text_matrix)
            album_folders = {n: self.category_folder(n) for n in names}
            output.mkdir(parents=True, exist_ok=True)
            root_key = self._output_key(output)
            seen_hashes, canonical_cache, new_other_paths = set(), {}, []
            added_hashes = []
            checked_faces = set()
            with self._connect() as db, ThreadPoolExecutor(max_workers=2) as loader:
                def cached_hash(path):
                    return self._scan_hash(db, path, cancel_event)[0]

                def existing_copy(digest):
                    if digest not in canonical_cache:
                        canonical_cache[digest] = self._existing_output(db, output, digest, cancel_event, hasher=cached_hash)
                    return canonical_cache[digest]

                def check_family(path, digest):
                    manual = self._manual_people(db, output, digest)
                    if manual is not None:
                        matches, count = [dict(member_id=member, score=1.0) for member in manual], 0
                    elif profiles:
                        matches, count = self._recognize_family(path, digest, profiles, face_threshold, cancel_event, db)
                    else:
                        matches, count = [], 0
                    if digest not in checked_faces:
                        stats['face_count'] += count
                        stats['family_recognized'] += bool(matches)
                        checked_faces.add(digest)
                    return matches

                def save_copy(item, parts, matches, is_other=False):
                    _cancelled(cancel_event)
                    try:
                        if self._fingerprint(item['path']) != item['fingerprint']:
                            raise OSError('Source image changed during the scan; scan it again.')
                        directory = self._subdirectory(output, parts)
                        destination = self._copy_verified(item['path'], directory, item['hash'], cancel_event)
                        self._record_output(db, output, item['hash'], destination)
                        self._remember_occurrence(db, output, item['path'], item['hash'], 'primary', destination)
                        self._record_family_matches(db, output, item['hash'], matches)
                        canonical_cache[item['hash']] = destination
                        added_hashes.append(item['hash'])
                        stats['others_count' if is_other else 'main_sorted'] += 1
                        if not is_other:
                            shown = self.category_display(parts[0] if parts[0] in self.categories else
                                                          (self._folder_owner(parts[0]) or parts[0]))
                            stats.setdefault('sorted_into', {})
                            stats['sorted_into'][shown] = stats['sorted_into'].get(shown, 0) + 1
                        if matches:
                            stats['family_sorted'] += 1
                        if is_other:
                            new_other_paths.append(str(destination))
                        return True
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        error(item['path'], 'copy', exc)
                        seen_hashes.discard(item['hash'])
                        return False

                def accept(item):
                    _cancelled(cancel_event)
                    matches = []
                    try:
                        matches = check_family(item['path'], item['hash'])
                    except ScanCancelled:
                        raise
                    except Exception as exc:
                        # A bad face in one file must not stop semantic sorting of the rest.
                        error(item['path'], 'face recognition', exc)
                    if names:
                        scores = self._category_scores(item['embedding'], names, text_matrix)
                        best = int(np.argmax(scores))
                        if float(scores[best]) >= confidence_threshold:
                            return save_copy(item, [album_folders[names[best]]], matches)
                    return save_copy(item, ['Others'], matches, is_other=True)

                offset = 0
                while offset < len(paths):
                    _cancelled(cancel_event)
                    chunk = paths[offset:offset + self.batch_size]
                    offset += len(chunk)
                    entries, pending, duplicates = [], [], []
                    for path in chunk:
                        _cancelled(cancel_event)
                        progress(f'Checking {Path(path).name}')
                        try:
                            p = Path(path)
                            if p.is_symlink() or not p.is_file():
                                raise OSError('The selected image is missing or is no longer a regular file.')
                            fingerprint = self._fingerprint(path)
                            # Unchanged files (same size and timestamps) reuse their saved hash.
                            digest, unchanged = self._scan_hash(db, path, cancel_event)
                            if self._fingerprint(path) != fingerprint:
                                raise OSError('Source changed while hashing; scan it again.')
                            if self._near_excluded(db, output, digest, cancel_event):
                                stats['near_excluded'] += 1
                                stats['similar_skipped'] += 1
                                stats['processed'] += 1
                                continue
                            source_key = self._source_key(path, digest)
                            # A pending decision describes one exact version of one source.
                            # If the source was edited, retire that stale review row.
                            db.execute("DELETE FROM input_occurrences WHERE output_root=? AND source_path=? "
                                       "AND file_hash<>? AND decision='pending'", (root_key, str(p.absolute()), digest))
                            db.commit()
                            known = db.execute('SELECT decision,relative_path FROM input_occurrences '
                                               'WHERE output_root=? AND source_key=?', (root_key, source_key)).fetchone()
                            existing = existing_copy(digest)
                            if known and existing is not None:
                                if known[0] == 'one':
                                    stats['duplicates_skipped'] += 1
                                    stats['duplicate_choices_remembered'] += 1
                                    stats['processed'] += 1
                                    continue
                                if known[0] in ('primary', 'both'):
                                    tracked = self._safe_tracked_path(output, known[1])
                                    valid = tracked is not None and cached_hash(tracked) == digest
                                    if not valid and known[0] == 'both':
                                        self._keep_duplicate_copy(db, output, path, digest, existing, cancel_event)
                                    elif not valid:
                                        self._remember_occurrence(db, output, path, digest, 'primary', existing)
                                    if profiles:
                                        matches = check_family(path, digest)
                                        self._record_family_matches(db, output, digest, matches)
                                    stats['already_sorted'] += 1
                                    stats['skipped_unchanged'] += bool(unchanged)
                                    stats['processed'] += 1
                                    seen_hashes.add(digest)
                                    continue
                            if existing is not None:
                                # V1.2 did not remember source paths. Bind its first rescan to its
                                # existing canonical copy; later distinct paths are reviewable duplicates.
                                primary = db.execute('SELECT 1 FROM input_occurrences WHERE output_root=? '
                                                     "AND file_hash=? AND decision IN ('primary','both') LIMIT 1",
                                                     (root_key, digest)).fetchone()
                                if known is None and primary is None:
                                    self._remember_occurrence(db, output, path, digest, 'primary', existing)
                                    if profiles:
                                        self._record_family_matches(db, output, digest, check_family(path, digest))
                                    stats['already_sorted'] += 1
                                else:
                                    duplicates.append((path, digest))
                                    stats['duplicates_skipped'] += 1
                                stats['processed'] += 1
                                seen_hashes.add(digest)
                                continue
                            if digest in seen_hashes:
                                duplicates.append((path, digest))
                                stats['duplicates_skipped'] += 1
                                stats['processed'] += 1
                                continue
                            seen_hashes.add(digest)
                            embedding = self._cached_embedding(db, digest)
                            item = dict(path=path, hash=digest, fingerprint=fingerprint, embedding=embedding)
                            entries.append(item)
                            if embedding is None:
                                pending.append(item)
                            else:
                                stats['cache_hits'] += 1
                        except ScanCancelled:
                            raise
                        except (OSError, ValueError, RuntimeError, sqlite3.DatabaseError) as exc:
                            error(path, 'read', exc)
                            stats['processed'] += 1
                    futures = [(item, loader.submit(self._prepare_image, item['path'])) for item in pending]
                    good_items, tensors = [], []
                    for item, future in futures:
                        _cancelled(cancel_event)
                        try:
                            tensor = future.result()
                            if self._fingerprint(item['path']) != item['fingerprint']:
                                raise OSError('Source changed while decoding; scan it again.')
                            good_items.append(item)
                            tensors.append(tensor)
                        except Exception as exc:
                            error(item['path'], 'decode', exc)
                            seen_hashes.discard(item['hash'])
                    if tensors:
                        progress(f'Encoding {len(tensors)} images on {self.device.upper()}')
                        vectors = self._encode_adaptive(tensors, cancel_event)
                        for item, embedding in zip(good_items, vectors):
                            item['embedding'] = embedding
                            self._save_embedding(db, item['hash'], embedding)
                            stats['embeddings_computed'] += 1
                    for item in entries:
                        _cancelled(cancel_event)
                        if item['embedding'] is not None:
                            accept(item)
                        stats['processed'] += 1
                    # The first copy must be committed before any incoming copy is queued.
                    for path, digest in duplicates:
                        _cancelled(cancel_event)
                        existing = existing_copy(digest)
                        if existing is not None:
                            known = db.execute('SELECT decision FROM input_occurrences WHERE output_root=? AND source_key=?',
                                               (root_key, self._source_key(path, digest))).fetchone()
                            if known and known[0] == 'both':
                                self._keep_duplicate_copy(db, output, path, digest, existing, cancel_event)
                            elif not known or known[0] not in ('one', 'primary'):
                                self._remember_occurrence(db, output, path, digest, 'pending')
                        else:
                            error(path, 'duplicate', 'Its first copy could not be saved. Retry this source image.')
                    del futures, tensors, good_items, entries, pending, duplicates
                    progress('Checking and sorting images')
                stats['duplicates_pending'] = db.execute('SELECT COUNT(*) FROM input_occurrences '
                                                         "WHERE output_root=? AND decision='pending'", (root_key,)).fetchone()[0]
            _cancelled(cancel_event)
            if added_hashes:
                try:
                    learned = self._learning_after_scan(output, added_hashes, cancel_event,
                        lambda done, total, message: progress(f'{message} ({done}/{total})'))
                    stats.update(learned)
                    into = stats.setdefault('sorted_into', {})
                    for shown, count in learned['learning_auto_albums'].items():
                        into[shown] = into.get(shown, 0) + count
                    for shown, count in learned['learning_from'].items():
                        if shown == 'Others':  # these were counted as Others while copying
                            stats['others_count'] -= count
                            stats['main_sorted'] += count
                        elif into.get(shown):
                            into[shown] -= count
                    stats['sorted_into'] = {k: v for k, v in into.items() if v > 0}
                    if learned['learning_errors']:
                        self._warn('Some photos could not be checked for your learning albums. See details.')
                except ScanCancelled:
                    raise
                except Exception as exc:
                    self._warn(f'Learning albums could not check the new photos; they were sorted as usual. {exc}')
                    self.logger.exception('Learning albums failed after the scan')
                new_other_paths = [p for p in new_other_paths if Path(p).is_file()]
            if new_other_paths:
                try:
                    report = self._regroup_others(output, options, cancel_event,
                        lambda done, total, message: progress(f'{message} ({done}/{total})'), new_other_paths)
                    stats.update(report)
                except ScanCancelled:
                    raise
                except (RuntimeError, ValueError, OSError, MemoryError, ImportError, sqlite3.DatabaseError) as exc:
                    self._warn(f'Grouping could not finish; copied images are preserved. {exc}')
                    self.logger.exception('Regrouping failed')
            if new_other_paths and captions['enabled'] and captions['automatic']:
                try:
                    progress('Checking unfamiliar discoveries with local captions')
                    extra = self._analyze_discoveries(output, cancel_event,
                        lambda done, total, message: progress(f'{message} ({done}/{total})'),
                        budget=self.MAX_AUTO_CAPTIONS, only_weak=True, group_settings=options)
                    for name in ('described', 'cached', 'concepts_verified', 'caption_remaining', 'caption_regrouped'):
                        stats['caption_cached' if name == 'cached' else name] = int(extra.get(name, 0))
                    stats['caption_errors'] = extra.get('errors', [])
                    for name in ('cluster_errors', 'naming_errors'):
                        if extra.get(name):
                            stats.setdefault(name, []).extend(extra[name])
                    stats['clusters_named'] = max(stats.get('clusters_named', 0), extra.get('clusters_named', 0))
                    if extra.get('cancelled'):
                        raise ScanCancelled()
                    if stats['caption_errors']:
                        self._warn('The photos were sorted, but some optional descriptions could not finish. See details.')
                except ScanCancelled:
                    raise
                except Exception as exc:
                    stats.setdefault('caption_errors', []).append(dict(path='', stage='caption analysis', error=str(exc)))
                    self._warn(f'Additional description analysis could not finish; copied photographs are preserved. {exc}')
                    self.logger.exception('Optional caption analysis failed')
            if new_other_paths:
                extra = self._safe_discovery_people(output, event=cancel_event,
                    progress=lambda done, total, message: progress(f'{message} ({done}/{total})'),
                    budget=self.AUTO_FACE_DISCOVERY_LIMIT)
                for name in ('face_photos_checked', 'face_cache_hits', 'face_remaining'):
                    stats[name] = int(extra.get(name, 0))
                stats['face_discovery_errors'] = extra.get('errors', [])
                if extra.get('cancelled'):
                    raise ScanCancelled()
                if extra.get('errors'):
                    self._warn('Some discovery faces could not be checked. Sorted photographs are preserved; see Details.')
            if stats['duplicates_pending']:
                self._warn(f"{stats['duplicates_pending']} extra exact duplicate(s) await Keep one / Keep both in Duplicates.")
        except ScanCancelled:
            stats['cancelled'] = True
            self.logger.info('Scan cancelled; completed copies and cached data retained')
        except Exception as exc:
            stats['fatal_error'] = str(exc)
            self.logger.exception('Scan failed')
            raise
        finally:
            stats['unique_labeled'] = stats['main_sorted'] + stats['others_count'] + stats['already_sorted']
            stats['elapsed_seconds'] = round(time.monotonic() - started, 3)
            if output is not None:
                try:
                    stats['discovered_clusters'] = self.get_discovered_clusters(output)
                except (OSError, ValueError) as exc:
                    self._warn(f'Could not refresh the output gallery: {exc}')
            if output is not None and stats['total_scanned']:
                try:
                    with self._connect() as activity_db:
                        self._log_activity(activity_db, output, 'scan',
                            f"Scanned {stats['processed']} photos" + (' (cancelled)' if stats['cancelled'] else ''),
                            dict(processed=stats['processed'], failed=stats['failed'],
                                 cancelled=stats['cancelled'], fatal_error=stats.get('fatal_error', '')))
                except (OSError, sqlite3.DatabaseError) as exc:
                    self._warn(f'Could not record recent activity: {exc}')
            try:
                _atomic_json(self.report_path, stats)
            except OSError as exc:
                self._warn(f'Could not save the scan report: {exc}')
            self.logger.info('Scan completed: %s', {k: v for k, v in stats.items()
                                                   if k not in ('errors', 'discovered_clusters', 'unsupported_files')})
            self._run_lock.release()
            progress('Cancelled safely' if stats['cancelled'] else
                     'Scan failed; see details' if 'fatal_error' in stats else 'Scan complete')
        return stats


    def get_category_images(self, output_folder, category_name):
        """Photos of one album; an album id maps to its (possibly renamed) folder."""
        return self._folder_images(output_folder, self.category_folder(category_name))

    def get_discovered_clusters(self, output_folder):
        directory = ImageSorterEngine._subdirectory(output_folder, ["Others"])
        if not directory.is_dir():
            return {}
        groups = {}
        for p in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
            if not p.is_symlink() and p.is_dir() and re.fullmatch(r"cluster_\d+", p.name):
                images = self._folder_images(directory, p.name)
                if images:
                    groups[p.name] = images
        loose = self._folder_images(output_folder, "Others")
        if loose:
            groups[UNCATEGORIZED] = loose
        return groups

    def get_output_categories(self, output_folder):
        """Album ids found in the library. A renamed album's folder maps back to its id."""
        root = Path(output_folder).resolve()
        if not root.is_dir():
            return []
        entries = self._category_name_entries()
        moved = {self._name_key(cid): cid for cid, entry in entries.items()
                 if self._name_key(entry['folder']) != self._name_key(cid)}
        result = []
        for p in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not p.is_dir() or p.is_symlink() or p.name.startswith("."):
                continue
            owner = self._folder_owner(p.name)
            if owner is None and self._name_key(p.name) in moved:
                cid = moved[self._name_key(p.name)]
                notice = (f'The folder "{p.name}" belongs to the album "{entries[cid]["name"]}", whose photos are now in '
                          f'the folder "{entries[cid]["folder"]}". Move any photos left in "{p.name}" there, then delete it.')
                if notice not in self.startup_warnings:
                    self.startup_warnings.append(notice)
                continue
            name = owner or p.name
            if name not in result:
                result.append(name)
        return result

    def move_images_to_category(self, image_paths, output_folder, target_category, cancel_event=None):
        """Move selected output copies, learn this explicit choice, and offer Undo."""
        with self._exclusive():
            return self._move_images_to_category(image_paths, output_folder, target_category, cancel_event)

    def _move_images_to_category(self, image_paths, output_folder, target_category, cancel_event=None):
        """Implementation shared by manual moves and accepted discoveries; lock held."""
        target = sanitize_name(target_category)
        if target not in self.categories:
            raise ValueError("Choose an existing main category.")
        output = self.validate_paths([], output_folder)
        directory = self._subdirectory(output, [self.category_folder(target)])
        sources = list(dict.fromkeys(str(Path(p).absolute()) for p in image_paths))
        for source in sources:
            if Path(source).is_symlink() or not _inside(source, output):
                raise ValueError("Only image copies inside the output folder may be moved.")
        moved, self.last_move_errors = [], []
        changes, learning_before, learning_hashes = [], [], set()
        with self._connect() as db:
            try:
                for source in sources:
                    _cancelled(cancel_event)
                    p = Path(source)
                    if p.parent.resolve() == directory.resolve():
                        continue
                    try:
                        if not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
                            raise OSError("The selected output image no longer exists or is unsupported.")
                        old_rel = p.resolve().relative_to(output).as_posix()
                        if any(part.startswith('.') for part in Path(old_rel).parts):
                            raise ValueError('Recovery files cannot be moved from the gallery.')
                        digest = self.get_file_hash(p, cancel_event)
                        if digest not in learning_hashes:
                            learning_before.extend(self._learning_snapshot(db, [digest]))
                            learning_hashes.add(digest)
                        destination = self._move_managed_copy(db, output, p, directory, digest, cancel_event)
                        changes.append(dict(old_rel=old_rel,
                                            new_rel=destination.relative_to(output).as_posix(), hash=digest))
                        moved.append(str(destination))
                        previous = self._folder_owner(Path(old_rel).parts[0]) or Path(old_rel).parts[0]
                        self._learn_category(db, digest, target, previous_category=previous)
                        self.logger.info("Moved output copy %s -> %s", p, destination)
                        if p.parent.parent == output / "Others" and re.fullmatch(r"cluster_\d+", p.parent.name):
                            try:
                                p.parent.rmdir()
                            except OSError:
                                pass
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        self.last_move_errors.append({"path": source, "stage": "move", "error": str(exc)})
                        self.logger.warning("Move failed for %s: %s", source, exc)
            finally:
                if changes:
                    self._record_action(db, output, 'move', dict(
                        moves=changes, learning_before=learning_before,
                        learning_hashes=sorted({m['hash'] for m in changes}),
                        label=f"Move {len(changes)} photo(s) to {self.category_display(target)}"))
                    db.commit()  # Completed moves remain undoable after cancellation.
        return moved

    def _undo_move_action(self, db, output, payload, event=None):
        """Restore only exact managed bytes; never overwrite an unrelated image."""
        output = Path(output).resolve()
        errors = []
        restored_hashes = set()
        for move in reversed(payload.get('moves', [])):
            _cancelled(event)
            digest, old_rel, new_rel = move['hash'], move['old_rel'], move['new_rel']
            try:
                old = self._safe_tracked_path(output, old_rel)
                new = self._safe_tracked_path(output, new_rel)
                if new is None:
                    # A previous partial Undo may already have restored this entry.
                    if old is not None and self.get_file_hash(old, event) == digest:
                        restored_hashes.add(digest)
                        continue
                    raise OSError('The moved photo is missing. Restore it before retrying Undo.')
                if self.get_file_hash(new, event) != digest:
                    raise OSError('The photo was edited after this action; Undo will not remove it.')
                parts = Path(old_rel).parts
                if not parts or Path(old_rel).is_absolute() or any(p in ('.', '..') for p in parts):
                    raise ValueError('Invalid saved Undo destination.')
                directory = self._subdirectory(output, list(parts[:-1]))
                if old is not None:
                    # Refuse to consume an independently restored identical copy:
                    # it may be an explicitly kept duplicate. Keep Undo reviewable.
                    raise OSError(f'The original filename is occupied: {old.name}. Move that file aside before Undo.')
                if (directory / parts[-1]).exists() or (directory / parts[-1]).is_symlink():
                    raise OSError('The original filename is occupied; Undo will not overwrite it.')
                restored = self._move_managed_copy(db, output, new, directory, digest, event, filename=parts[-1])
                if restored.name != parts[-1]:
                    self._warn(f'Undo restored a photo with a collision-safe name: {restored.name}')
                restored_hashes.add(digest)
            except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                errors.append(dict(path=new_rel, error=str(exc)))
        # Restore supervision only for fully restored content hashes; partially
        # moved identical copies must keep their current learned preference.
        failed_hashes = {m['hash'] for m in payload.get('moves', [])
                         if any(e['path'] == m['new_rel'] for e in errors)}
        restored_hashes -= failed_hashes
        if restored_hashes and payload.get('restore_learning', True):
            self._restore_learning_snapshot(db, payload.get('learning_before', []), sorted(restored_hashes))
        return dict(errors=errors)

    def promote_cluster(self, output_folder, cluster_name, new_category_name, description="", cancel_event=None):
        _cancelled(cancel_event)
        if not re.fullmatch(r"cluster_\d+", cluster_name or ""):
            raise ValueError("Select a numbered cluster to promote.")
        output = self.validate_paths([], output_folder)
        cluster = self._subdirectory(output, ["Others", cluster_name])
        images = self.get_category_images(cluster.parent, cluster_name)
        if not images:
            raise ValueError("This cluster has no images left to promote.")
        typed = ' '.join(str(new_category_name or '').split())
        # The shown name of an existing (possibly renamed) album adds the photos to that album.
        clean = next((cid for cid in self.categories if self.category_display(cid).casefold() == typed.casefold()), None)
        clean = clean or sanitize_name(new_category_name)
        with self._exclusive():
            new_album = clean not in self.categories
            updated = dict(self.categories)
            updated[clean] = (description or '').strip() or self.categories.get(clean, '') or clean.replace('_', ' ')
            self._write_categories(updated)
            if new_album and typed and typed != clean.replace('_', ' '):
                try:
                    shown = self._album_display_name(typed)
                    folder = folder_display_name(shown)
                    self._check_album_name_free(output, clean, shown, folder)
                    self._set_category_name_entries({clean: dict(name=shown, folder=folder)})
                except ValueError:
                    pass  # the album keeps its plain folder name
            self._move_images_to_category(images, output, clean, cancel_event)
        if self.last_move_errors:
            raise RuntimeError("Some cluster images could not be moved. Completed moves are kept. "
                               "Refresh the gallery and retry the remaining images; see sorter.log.")
        return clean

    # ----------------------- Exact duplicate decisions ------------------------

    @staticmethod
    def _safe_tracked_path(output, relative):
        root = Path(output).resolve()
        rel = Path(relative or '')
        if not relative or rel.is_absolute() or any(p in ('..', '.') for p in rel.parts):
            return None
        path = root
        for part in rel.parts:
            path = path / part
            if path.is_symlink():
                return None
        if not _inside(path, root) or not path.is_file():
            return None
        return path

    @staticmethod
    def _source_key(path, digest):
        normalized = os.path.normcase(str(Path(path).expanduser().absolute()))
        return hashlib.sha256((normalized + '\0' + digest).encode('utf-8')).hexdigest()

    def _remember_occurrence(self, db, output, path, digest, decision, destination=None):
        relative = Path(destination).resolve().relative_to(Path(output).resolve()).as_posix() if destination else None
        db.execute('INSERT INTO input_occurrences VALUES(?,?,?,?,?,?) '
                   'ON CONFLICT(output_root,source_key) DO UPDATE SET decision=excluded.decision, '
                   'relative_path=excluded.relative_path,source_path=excluded.source_path',
                   (self._output_key(output), self._source_key(path, digest), str(Path(path).absolute()),
                    digest, decision, relative))
        db.commit()

    def _move_tracking(self, db, output, source, destination, digest):
        """Relocate one managed copy without replacing another kept copy's identity."""
        key = self._output_key(output)
        old = Path(source).resolve().relative_to(Path(output).resolve()).as_posix()
        new = Path(destination).resolve().relative_to(Path(output).resolve()).as_posix()
        row = db.execute('SELECT relative_path FROM outputs WHERE output_root=? AND file_hash=?', (key, digest)).fetchone()
        if row is None or row[0] == old:
            db.execute('INSERT OR REPLACE INTO outputs VALUES(?,?,?)', (key, digest, new))
        db.execute('DELETE FROM output_files WHERE output_root=? AND relative_path=?', (key, old))
        db.execute('INSERT OR REPLACE INTO output_files VALUES(?,?,?)', (key, new, digest))
        db.execute('UPDATE input_occurrences SET relative_path=? WHERE output_root=? AND relative_path=?',
                   (new, key, old))
        self._relocate_management_metadata(db, output, old, new, digest)
        self._update_category_move_journal(db, output, old, new, digest)
        db.commit()

    def get_duplicate_groups(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        key = self._output_key(output)
        groups = {}
        with self._connect() as db:
            rows = db.execute('SELECT source_key,source_path,file_hash FROM input_occurrences '
                              "WHERE output_root=? AND decision='pending' ORDER BY rowid", (key,)).fetchall()
            for source_key, source, digest in rows:
                if self._near_excluded(db, output, digest):
                    continue
                if digest not in groups:
                    existing = self._existing_output(db, output, digest, None)
                    if existing is None:
                        # A missing canonical photo must be recovered by rescanning before resolving.
                        continue
                    groups[digest] = dict(id=digest, kind='exact',
                        existing=dict(id='existing:' + digest, name=existing.name, path=str(existing)), incoming=[])
                groups[digest]['incoming'].append(dict(id=source_key, name=Path(source).name, path=source))
        for group in groups.values():
            group['count'] = len(group['incoming']) + 1
        return list(groups.values())

    def _keep_duplicate_copy(self, db, output, source, digest, existing, event=None):
        source = Path(source)
        if source.is_symlink() or not source.is_file() or _inside(source, output):
            raise ValueError('The original duplicate is unavailable or is inside the output folder.')
        stamp = self._fingerprint(source)
        if self.get_file_hash(source, event) != digest:
            raise OSError('The duplicate source changed. Scan its current version before keeping it.')
        directory = self._subdirectory(output, list(existing.parent.relative_to(output).parts))
        destination = self._copy_verified(source, directory, digest, event)
        if self._fingerprint(source) != stamp:
            # A verified copy is safe to retain; the original is never touched.
            self._warn(f'Source metadata changed after copying {source.name}; its verified copy was retained.')
        self._record_output(db, output, digest, destination, canonical=False)
        self._remember_occurrence(db, output, source, digest, 'both', destination)
        return destination

    def resolve_duplicate(self, output_folder, group_id, choice, cancel_event=None):
        if choice not in ('one', 'both'):
            raise ValueError('Choose Keep one or Keep both.')
        if not re.fullmatch(r'[0-9a-f]{64}', str(group_id)):
            raise ValueError('Invalid duplicate group. Refresh the duplicate list.')
        output = self.validate_paths([], output_folder)
        report = dict(kept_extra=0, skipped_extra=0, errors=[], cancelled=False)
        with self._exclusive(), self._connect() as db:
            rows = db.execute('SELECT source_key,source_path FROM input_occurrences '
                              "WHERE output_root=? AND file_hash=? AND decision='pending' ORDER BY rowid",
                              (self._output_key(output), group_id)).fetchall()
            if not rows:
                return report
            existing = self._existing_output(db, output, group_id, cancel_event)
            if existing is None:
                raise ValueError('The existing sorted photo is missing or changed. Rescan its original first.')
            try:
                for source_key, source in rows:
                    _cancelled(cancel_event)
                    try:
                        if choice == 'one':
                            self._remember_occurrence(db, output, source, group_id, 'one')
                            report['skipped_extra'] += 1
                        else:
                            self._keep_duplicate_copy(db, output, source, group_id, existing, cancel_event)
                            report['kept_extra'] += 1
                    except ScanCancelled:
                        raise
                    except (OSError, ValueError, sqlite3.DatabaseError) as exc:
                        report['errors'].append(dict(path=source, error=str(exc)))
            except ScanCancelled:
                report['cancelled'] = True
        return report


    # --------------------------- Family recognition ---------------------------

    @contextmanager
    def _exclusive(self):
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError('Wait for the current operation to finish.')
        try:
            yield
        finally:
            self._run_lock.release()

    def _legacy_ensure_face_models(self, event=None):
        """Fetch exact, checksum-verified weights. No photograph is uploaded."""
        if self._face_recognizer is not None:
            return
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError('Family recognition needs OpenCV. Run: '
                               'python -m pip install "opencv-python>=4.8,<5"') from exc
        if not hasattr(cv2, 'FaceDetectorYN') or not hasattr(cv2, 'FaceRecognizerSF'):
            raise RuntimeError('This OpenCV build lacks YuNet/SFace. Install opencv-python >=4.8,<5.')
        directory = self.data_dir / 'models'
        if directory.is_symlink():
            raise ValueError('The models folder must be a real folder, not a symbolic link.')
        directory.mkdir(parents=True, exist_ok=True)
        for name, spec in FACE_MODELS.items():
            _cancelled(event)
            path = directory / name
            if path.is_symlink():
                raise ValueError(f'Model file is a symbolic link: {name}')
            valid = (path.is_file() and path.stat().st_size == spec['size']
                     and self.get_file_hash(path, event) == spec['sha256'])
            if valid:
                continue
            url = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
                   + spec['directory'] + '/' + name)
            temporary = None
            try:
                request = urllib.request.Request(url, headers={'User-Agent': 'SmartSort/1.3'})
                with urllib.request.urlopen(request, timeout=25) as response:
                    with tempfile.NamedTemporaryFile(dir=directory, prefix='.download-', delete=False) as f:
                        temporary = Path(f.name)
                        digest, size = hashlib.sha256(), 0
                        while True:
                            _cancelled(event)
                            chunk = response.read(256 * 1024)
                            if not chunk:
                                break
                            size += len(chunk)
                            if size > spec['size']:
                                raise ValueError('Downloaded model is larger than the expected file.')
                            digest.update(chunk)
                            f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())
                if size != spec['size'] or digest.hexdigest() != spec['sha256']:
                    raise ValueError('Model download did not match the official checksum.')
                _cancelled(event)
                os.replace(temporary, path)
            except ScanCancelled:
                raise
            except Exception as exc:
                raise RuntimeError(f'Could not download/verify {name}: {exc}. Connect to the internet '
                                   f'and retry, or place the official model in {directory}.') from exc
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        try:
            detector = cv2.FaceDetectorYN.create(
                str(directory / 'face_detection_yunet_2023mar.onnx'), '', (320, 320),
                score_threshold=0.85, nms_threshold=0.3, top_k=5000)
            recognizer = cv2.FaceRecognizerSF.create(
                str(directory / 'face_recognition_sface_2021dec.onnx'), '')
        except Exception as exc:
            raise RuntimeError(f'OpenCV could not load the face models: {exc}') from exc
        self._cv, self._face_detector, self._face_recognizer = cv2, detector, recognizer

    def _extract_faces(self, path, event=None, include_thumbnails=False):
        """Detect and align all usable faces; unknown-face features stay in memory only."""
        _cancelled(event)
        with self._face_lock:
            self._ensure_face_models(event)
            with open_rgb(path) as image:
                # A bounded working image keeps high-resolution iPhone photos affordable.
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                rgb = np.asarray(image)
                bgr = self._cv.cvtColor(rgb, self._cv.COLOR_RGB2BGR)
            height, width = bgr.shape[:2]
            self._face_detector.setInputSize((width, height))
            _, detected = self._face_detector.detect(bgr)
            if detected is None:
                return []
            results = []
            for face in sorted(detected, key=lambda row: (float(row[0]), float(row[1]))):
                _cancelled(event)
                # Tiny detections do not supply enough detail for reliable family matching.
                if min(float(face[2]), float(face[3])) < 32:
                    continue
                aligned = self._face_recognizer.alignCrop(bgr, face)
                feature = np.asarray(self._face_recognizer.feature(aligned), dtype=np.float32).ravel().copy()
                feature = self._validate_face_feature(feature)
                item = dict(index=len(results), feature=feature,
                            bbox=[round(float(v), 2) for v in face[:4]],
                            detection_score=round(float(face[-1]), 4))
                if include_thumbnails:
                    thumb = Image.fromarray(self._cv.cvtColor(aligned, self._cv.COLOR_BGR2RGB))
                    try:
                        buf = io.BytesIO()
                        thumb.save(buf, 'JPEG', quality=86)
                        item['thumbnail'] = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
                    finally:
                        thumb.close()
                results.append(item)
            return results

    @staticmethod
    def _validate_face_feature(value):
        feature = np.asarray(value, dtype=np.float32).ravel()
        if feature.size != 128 or not np.isfinite(feature).all():
            raise ValueError('Invalid SFace reference vector.')
        norm = float(np.linalg.norm(feature))
        if norm < 1e-8:
            raise ValueError('Empty face reference vector.')
        return feature / norm

    def prepare_family_references(self, paths, cancel_event=None, progress_callback=None):
        paths = list(dict.fromkeys(str(Path(p).expanduser().absolute()) for p in paths))
        if not 1 <= len(paths) <= MAX_FAMILY_REFERENCES:
            raise ValueError(f'Select 1–{MAX_FAMILY_REFERENCES} reference images at a time; 7–9 are recommended.')
        results = []
        with self._exclusive():
            if progress_callback:
                progress_callback(0, len(paths), 'Loading face models')
            self._ensure_face_models(cancel_event)
            for i, path in enumerate(paths):
                _cancelled(cancel_event)
                row = dict(path=path, faces=[])
                try:
                    p = Path(path)
                    if p.is_symlink() or not p.is_file() or p.suffix.lower() not in VALID_EXTENSIONS:
                        raise ValueError('Select a supported image file, not a symbolic link.')
                    fingerprint = self._fingerprint(p)
                    row['file_hash'] = self.get_file_hash(p, cancel_event)
                    row['faces'] = self._extract_faces(p, cancel_event, include_thumbnails=True)
                    if self._fingerprint(p) != fingerprint:
                        raise OSError('Reference image changed while reading it; select it again.')
                    if not row['faces']:
                        row['error'] = 'No usable face found. Try a clearer, closer photograph.'
                except ScanCancelled:
                    raise
                except Exception as exc:
                    row['error'] = str(exc)
                    row['faces'] = []
                results.append(row)
                if progress_callback:
                    progress_callback(i + 1, len(paths), f'Reading reference {p.name}')
        return results

    @staticmethod
    def _member_name(name):
        name = str(name).strip()
        if not name or len(name) > 60 or any(ord(c) < 32 for c in name):
            raise ValueError('Enter a family member name containing 1–60 visible characters.')
        return name

    def family_members(self):
        with self._connect() as db:
            rows = db.execute('SELECT id,name FROM family_members ORDER BY created,id').fetchall()
            result = []
            for member_id, name in rows:
                count = db.execute('SELECT COUNT(*) FROM family_references WHERE member_id=?', (member_id,)).fetchone()[0]
                preview = db.execute('SELECT thumbnail FROM family_references WHERE member_id=? ORDER BY rowid LIMIT 1',
                                     (member_id,)).fetchone()
                result.append(dict(id=member_id, name=name, references=count,
                                   active=count >= MIN_FAMILY_REFERENCES, preview=preview[0] if preview else None))
            return result

    def family_references(self, member_id):
        with self._connect() as db:
            return [dict(id=r[0], file_hash=r[1], thumbnail=r[2], face_index=r[3], source_name=r[4])
                    for r in db.execute('SELECT id,file_hash,thumbnail,face_index,source_name '
                                        'FROM family_references WHERE member_id=? ORDER BY rowid', (member_id,))]

    def save_family_member(self, name, reference_faces, member_id=None):
        name = self._member_name(name)
        if not isinstance(reference_faces, (list, tuple)) or len(reference_faces) > MAX_FAMILY_REFERENCES:
            raise ValueError('Invalid reference selection.')
        prepared = {}
        for row in reference_faces:
            digest = str(row.get('file_hash', ''))
            if not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise ValueError('Invalid reference image hash. Select the references again.')
            feature = self._validate_face_feature(row['feature'])
            thumbnail = str(row.get('thumbnail', ''))
            if not thumbnail.startswith('data:image/jpeg;base64,') or len(thumbnail) > 200000:
                raise ValueError('Invalid reference thumbnail.')
            prepared[digest] = (feature.astype('<f4').tobytes(), thumbnail,
                                int(row.get('face_index', row.get('index', 0))), str(row.get('source_name', ''))[:240])
        with self._exclusive(), self._connect() as db:
            if member_id is None:
                member_id = uuid.uuid4().hex
                existing = set()
            else:
                if not db.execute('SELECT 1 FROM family_members WHERE id=?', (member_id,)).fetchone():
                    raise ValueError('This family profile no longer exists.')
                existing = {r[0] for r in db.execute('SELECT file_hash FROM family_references WHERE member_id=?', (member_id,))}
            count = len(existing | prepared.keys())
            if count < MIN_FAMILY_REFERENCES:
                raise ValueError('Choose at least 2 different reference photographs. Add more varied references later for better coverage.')
            if count > MAX_FAMILY_REFERENCES:
                raise ValueError(f'A profile can hold up to {MAX_FAMILY_REFERENCES} reference photographs.')
            if any(r[0] != member_id and r[1].casefold() == name.casefold()
                   for r in db.execute('SELECT id,name FROM family_members')):
                raise ValueError('A family member already has that name. Edit their existing profile.')
            db.execute('INSERT INTO family_members VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name',
                       (member_id, name, time.time()))
            for digest, (feature, thumb, index, source_name) in prepared.items():
                # Re-selecting a photo updates its chosen face rather than creating duplicate references.
                db.execute('INSERT INTO family_references VALUES(?,?,?,?,?,?,?) '
                           'ON CONFLICT(member_id,file_hash) DO UPDATE SET feature=excluded.feature, '
                           'thumbnail=excluded.thumbnail,face_index=excluded.face_index,source_name=excluded.source_name',
                           (uuid.uuid4().hex, member_id, digest, feature, thumb, index, source_name))
            db.execute('DELETE FROM family_checks')
        return member_id

    def rename_family_member(self, member_id, name):
        name = self._member_name(name)
        with self._exclusive(), self._connect() as db:
            if not db.execute('SELECT 1 FROM family_members WHERE id=?', (member_id,)).fetchone():
                raise ValueError('This family profile no longer exists.')
            if any(r[0] != member_id and r[1].casefold() == name.casefold()
                   for r in db.execute('SELECT id,name FROM family_members')):
                raise ValueError('A family member already has that name.')
            db.execute('UPDATE family_members SET name=? WHERE id=?', (name, member_id))
        return True

    def remove_family_reference(self, reference_id):
        with self._exclusive(), self._connect() as db:
            row = db.execute('SELECT member_id FROM family_references WHERE id=?', (reference_id,)).fetchone()
            if row is None:
                raise ValueError('This reference no longer exists.')
            db.execute('DELETE FROM family_references WHERE id=?', (reference_id,))
            db.execute('DELETE FROM family_checks')
            count = db.execute('SELECT COUNT(*) FROM family_references WHERE member_id=?', row).fetchone()[0]
            if count < MIN_FAMILY_REFERENCES:
                db.execute('DELETE FROM family_matches WHERE member_id=?', row)
        return True

    def remove_family_member(self, member_id):
        with self._exclusive(), self._connect() as db:
            db.execute('DELETE FROM family_references WHERE member_id=?', (member_id,))
            db.execute('DELETE FROM family_matches WHERE member_id=?', (member_id,))
            db.execute('DELETE FROM family_members WHERE id=?', (member_id,))
            db.execute('DELETE FROM family_checks')
        return True

    def _family_profiles(self):
        profiles = []
        with self._connect() as db:
            for member_id, name in db.execute('SELECT id,name FROM family_members ORDER BY id').fetchall():
                vectors = []
                for (blob,) in db.execute('SELECT feature FROM family_references WHERE member_id=? ORDER BY id', (member_id,)):
                    try:
                        vectors.append(self._validate_face_feature(np.frombuffer(blob, dtype='<f4')))
                    except (ValueError, TypeError):
                        self._warn(f'An invalid reference for {name} was ignored. Re-add that reference.')
                if len(vectors) >= MIN_FAMILY_REFERENCES:
                    profiles.append(dict(id=member_id, name=name, features=np.asarray(vectors, dtype=np.float32)))
        return profiles

    @staticmethod
    def _legacy_match_family_faces(faces, profiles, threshold=FACE_THRESHOLD, margin=FACE_MARGIN):
        """Require support from two examples and a clear gap to another identity."""
        recognized = {}
        for face in faces:
            feature = ImageSorterEngine._validate_face_feature(face['feature'] if isinstance(face, dict) else face)
            candidates = []
            for profile in profiles:
                refs = np.asarray(profile['features'], dtype=np.float32)
                if len(refs) < MIN_FAMILY_REFERENCES:
                    continue
                scores = np.sort(refs @ feature)
                best, second = float(scores[-1]), float(scores[-2])
                candidates.append(((best + second) / 2, second, str(profile['id'])))
            candidates.sort(reverse=True)
            if not candidates:
                continue
            score, second, member_id = candidates[0]
            runner_up = candidates[1][0] if len(candidates) > 1 else -1.0
            if score >= threshold and second >= threshold - .08 and score - runner_up >= margin:
                recognized[member_id] = max(recognized.get(member_id, -1.0), score)
        return [dict(member_id=k, score=round(float(v), 6)) for k, v in sorted(recognized.items())]

    @staticmethod
    def _legacy_family_signature(profiles, threshold):
        h = hashlib.sha256(f'SFace2021dec|YuNet2023mar|1600px|min32|{threshold:.6f}|{FACE_MARGIN}'.encode())
        for profile in profiles:
            h.update(profile['id'].encode())
            h.update(np.asarray(profile['features'], dtype='<f4').tobytes())
        return h.hexdigest()

    def _recognize_family(self, path, digest, profiles, threshold, event, db):
        if not profiles:
            return [], 0
        signature = self._family_signature(profiles, threshold)
        row = db.execute('SELECT matches,face_count FROM family_checks WHERE file_hash=? AND signature=?',
                         (digest, signature)).fetchone()
        if row is not None:
            try:
                saved = json.loads(row[0])
                allowed = {p['id'] for p in profiles}
                if isinstance(saved, list) and all(isinstance(v, dict) and v.get('member_id') in allowed
                                                   and isinstance(v.get('score'), (float, int))
                                                   and np.isfinite(v['score']) for v in saved):
                    self._save_face_presence(db, digest, int(row[1]))
                    db.commit()
                    return saved, int(row[1])
            except (ValueError, TypeError, KeyError):
                pass
        stamp = self._fingerprint(path)
        if self.get_file_hash(path, event) != digest or self._fingerprint(path) != stamp:
            raise OSError('Image changed before face checking; scan it again.')
        faces = self._extract_faces(path, event, include_thumbnails=True)
        if self._fingerprint(path) != stamp or self.get_file_hash(path, event) != digest:
            raise OSError('Image changed during face checking; no face result was cached.')
        # Keep the faces too, so people who appear in several photos can be suggested.
        self._store_face_index(db, digest, faces)
        matches = self._match_family_faces(faces, profiles, threshold)
        db.execute('INSERT OR REPLACE INTO family_checks VALUES(?,?,?,?)',
                   (digest, signature, json.dumps(matches), len(faces)))
        db.commit()
        return matches, len(faces)

    def _record_family_matches(self, db, output, digest, matches):
        key = self._output_key(output)
        manual = self._manual_people(db, output, digest)
        if manual is not None:
            matches = [dict(member_id=member, score=1.0) for member in manual]
        db.execute('DELETE FROM family_matches WHERE output_root=? AND file_hash=?', (key, digest))
        for match in matches:
            db.execute('INSERT INTO family_matches VALUES(?,?,?,?)',
                       (key, digest, match['member_id'], float(match['score'])))
        db.commit()

    def family_labels(self, output_folder):
        output = Path(output_folder).expanduser().resolve()
        result = {}
        with self._connect() as db:
            rows = db.execute('SELECT f.relative_path,m.member_id FROM output_files f '
                              'JOIN family_matches m ON f.output_root=m.output_root AND f.file_hash=m.file_hash '
                              'JOIN family_members p ON p.id=m.member_id WHERE f.output_root=?',
                              (self._output_key(output),)).fetchall()
        for relative, member_id in rows:
            if any(part.startswith('.') for part in Path(relative).parts):
                continue
            path = self._safe_tracked_path(output, relative)
            if path is not None:
                result.setdefault(str(path), []).append(member_id)
        return result

    def get_family_albums(self, output_folder):
        result = {m['id']: [] for m in self.family_members()}
        for path, members in self.family_labels(output_folder).items():
            for member_id in members:
                result.setdefault(member_id, []).append(path)
        return result

    def recheck_family(self, output_folder, threshold=FACE_THRESHOLD, cancel_event=None, progress_callback=None):
        if not np.isfinite(threshold) or not .35 <= threshold <= .90:
            raise ValueError('Face threshold must be between 0.35 and 0.90.')
        output = self.validate_paths([], output_folder)
        with self._exclusive():
            profiles = self._family_profiles()
            if not profiles:
                raise ValueError('Add an active person with at least 2 approved references first.')
            files = []
            for category in self.get_output_categories(output):
                if category != 'Others':
                    files.extend(self.get_category_images(output, category))
            for paths in self.get_discovered_clusters(output).values():
                files.extend(paths)
            if len(files) > MAX_SCAN_IMAGES:
                raise ValueError(f'Family rechecking is limited to {MAX_SCAN_IMAGES:,} output photographs.')
            if files:
                self._ensure_face_models(cancel_event)
            report = dict(family_checked=0, family_recognized=0, face_count=0, errors=[], cancelled=False)
            with self._connect() as db:
                try:
                    for i, path in enumerate(files):
                        _cancelled(cancel_event)
                        try:
                            stamp = self._fingerprint(path)
                            digest = self.get_file_hash(path, cancel_event)
                            manual = self._manual_people(db, output, digest)
                            if manual is not None:
                                matches, count = [dict(member_id=member, score=1.0) for member in manual], 0
                            else:
                                matches, count = self._recognize_family(path, digest, profiles, threshold, cancel_event, db)
                            if self._fingerprint(path) != stamp:
                                raise OSError('Output image changed during face checking.')
                            self._record_output(db, output, digest, path, canonical=False)
                            self._record_family_matches(db, output, digest, matches)
                            report['family_checked'] += 1
                            report['family_recognized'] += bool(matches)
                            report['face_count'] += count
                        except ScanCancelled:
                            raise
                        except Exception as exc:
                            report['errors'].append(dict(path=str(path), error=str(exc)))
                        if progress_callback:
                            progress_callback(i + 1, len(files), 'Updating family albums')
                except ScanCancelled:
                    report['cancelled'] = True
            return report

    def close(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
