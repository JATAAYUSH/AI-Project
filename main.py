from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import settings
from src.database import FaceRepository
from src.dataset import collect_faces
from src.recognize import recognize_from_image, recognize_from_webcam
from src.train import train_model
from src.utils.logging import configure_logging
from src.utils.names import clean_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Restart-safe facial recognition system.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="Capture face samples for a person.")
    collect.add_argument("--name", required=True)
    collect.add_argument("--samples", type=int, default=20)
    collect.add_argument("--camera", type=int, default=0)

    train = subparsers.add_parser("train", help="Rebuild embeddings from dataset images.")
    train.add_argument("--min-size", type=int, default=40)

    recognize = subparsers.add_parser("recognize", help="Recognize faces from webcam.")
    recognize.add_argument("--camera", type=int, default=0)
    recognize.add_argument("--threshold", type=float, default=None)

    image = subparsers.add_parser("recognize-image", help="Recognize faces in an image.")
    image.add_argument("--image", required=True)
    image.add_argument("--threshold", type=float, default=None)

    subparsers.add_parser("init-db", help="Create or upgrade the SQLite database.")
    subparsers.add_parser("list-people", help="List registered people.")

    rename = subparsers.add_parser("rename-person", help="Rename a registered user.")
    rename.add_argument("--id", required=True)
    rename.add_argument("--name", required=True)

    delete = subparsers.add_parser("delete-person", help="Delete a registered user.")
    delete.add_argument("--id", required=True)

    history = subparsers.add_parser("history", help="Show recent recognition events.")
    history.add_argument("--limit", type=int, default=20)

    subparsers.add_parser("backup-db", help="Create a SQLite backup.")

    export_cmd = subparsers.add_parser("export-db", help="Export people and embeddings as JSON.")
    export_cmd.add_argument("--output", default=None)

    import_cmd = subparsers.add_parser("import-db", help="Import people and embeddings from JSON.")
    import_cmd.add_argument("--input", required=True)

    return parser


def _read_int(prompt: str, default: int) -> int:
    value = input(f"{prompt} [{default}]: ").strip()
    return default if not value else int(value)


def _read_float(prompt: str, default: float) -> float:
    value = input(f"{prompt} [{default}]: ").strip()
    return default if not value else float(value)


def run_interactive_menu() -> None:
    while True:
        print()
        print("Facial Recognition System")
        print("1. Collect face samples")
        print("2. Rebuild embeddings from dataset")
        print("3. Recognize from webcam")
        print("4. Recognize from image")
        print("5. List people")
        print("6. Recognition history")
        print("7. Backup database")
        print("8. Export database")
        print("9. Delete person")
        print("10. Exit")

        choice = input("Choose an option: ").strip()
        repository = FaceRepository()
        try:
            if choice == "1":
                collect_faces(input("Person name: ").strip(), _read_int("Samples", 20), _read_int("Camera index", 0))
            elif choice == "2":
                train_model(_read_int("Minimum face size", 40))
            elif choice == "3":
                recognize_from_webcam(
                    _read_int("Camera index", 0),
                    _read_float("Similarity threshold", settings.recognition_threshold),
                )
            elif choice == "4":
                recognize_from_image(
                    input("Image path: ").strip().strip('"'),
                    _read_float("Similarity threshold", settings.recognition_threshold),
                )
            elif choice == "5":
                print_people(repository)
            elif choice == "6":
                print_history(repository, _read_int("Rows to show", 20))
            elif choice == "7":
                print(f"Backup written to {repository.backup()}")
            elif choice == "8":
                print(f"Export written to {repository.export_json()}")
            elif choice == "9":
                repository.delete_person(input("Person ID: ").strip())
                print("Person deleted.")
            elif choice == "10":
                return
            else:
                print("Please choose a number from 1 to 10.")
        except Exception as error:
            print(f"Error: {error}")


def print_people(repository: FaceRepository) -> None:
    rows = repository.list_people()
    if not rows:
        print("No people stored yet.")
        return
    print()
    print("ID                                    Name                 Samples  Created")
    print("------------------------------------  -------------------  -------  --------------------")
    for row in rows:
        print(f"{row.id:<36}  {row.name:<19}  {row.sample_count:<7}  {row.created_at}")


def print_history(repository: FaceRepository, limit: int = 20) -> None:
    rows = repository.recent_recognitions(limit)
    if not rows:
        print("No recognition events stored yet.")
        return
    print()
    print("Source  Person               Similarity  Threshold  Time")
    print("------  -------------------  ----------  ---------  --------------------")
    for row in rows:
        print(
            f"{row['source']:<7} {row['person_name']:<20} "
            f"{row['similarity']:<11.3f} {row['threshold']:<10.3f} {row['recognized_at']}"
        )


def main() -> None:
    configure_logging()
    if len(sys.argv) == 1:
        run_interactive_menu()
        return

    args = build_parser().parse_args()
    repository = FaceRepository()

    if args.command == "collect":
        collect_faces(args.name, args.samples, args.camera)
    elif args.command == "train":
        train_model(args.min_size)
    elif args.command == "recognize":
        recognize_from_webcam(args.camera, args.threshold)
    elif args.command == "recognize-image":
        recognize_from_image(args.image, args.threshold)
    elif args.command == "init-db":
        print(f"Database ready: {repository.database_path}")
    elif args.command == "list-people":
        print_people(repository)
    elif args.command == "rename-person":
        repository.rename_person(args.id, clean_name(args.name))
        print("Person renamed.")
    elif args.command == "delete-person":
        repository.delete_person(args.id)
        print("Person deleted.")
    elif args.command == "history":
        print_history(repository, args.limit)
    elif args.command == "backup-db":
        print(f"Backup written to {repository.backup()}")
    elif args.command == "export-db":
        print(f"Export written to {repository.export_json(Path(args.output) if args.output else None)}")
    elif args.command == "import-db":
        repository.import_json(Path(args.input))
        print("Import complete.")


if __name__ == "__main__":
    main()
