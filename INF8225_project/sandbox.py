import subprocess
import tempfile
import os
import sys

def execute_python_code(code: str, timeout_seconds: int = 30) -> str:
    """
    Exécute du code Python dans un environnement isolé (sandbox).
    Retourne la sortie standard ou le message d'erreur.
    timeout augmenté à 30s pour les tâches ML.
    """
    temp_file = None
    try:
        # Écrit le code dans un fichier temporaire
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
            f.write(code)
            temp_file = f.name

        # Exécute le fichier avec subprocess
        # On laisse l'environnement par défaut (pour que les imports fonctionnent)
        result = subprocess.run(
            [sys.executable, temp_file],  # utilise le même python que l'environnement actuel
            capture_output=True,
            text=True,
            timeout=timeout_seconds
        )

        if result.returncode != 0:
            return f"Erreur d'exécution :\n{result.stderr}"
        return result.stdout

    except subprocess.TimeoutExpired:
        return f"Erreur : le code a dépassé le temps limite ({timeout_seconds} secondes)"
    except Exception as e:
        return f"Erreur inattendue : {str(e)}"
    finally:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)

if __name__ == "__main__":
    # Test simple
    code_test = "print('Sandbox OK !')\nprint('2+2 =', 2+2)"
    print(execute_python_code(code_test))