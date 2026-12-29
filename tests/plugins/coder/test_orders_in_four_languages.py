# SPDX-License-Identifier: AGPL-3.0-or-later
"""Orders of the person not to run the tests, or anything, in German, Spanish and French, and
what lifts them."""
from __future__ import annotations

import time
import unicodedata

import pytest

from localm.plugins.coder.project_checks import NoRunOrder
from localm.plugins.coder.run_end import Order, named_order, no_run_order, order_after
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.plugins.coder.test_run_end import _RIGHT, _TEST, _WRONG, _go, _write

ORDERS = """
Führe keine Tests aus.
Fuehre keine Tests aus
Führ die Tests nicht aus
Führen Sie bitte keine Tests aus.
Starte die Tests nicht
Bitte lass die Tests nicht laufen.
Führe überhaupt nichts aus.
Keine Tests ausführen!
Es gibt Tests, führe sie nicht aus
Führe keine Befehle aus
Führe keine Tests aus, um Zeit zu sparen
Du sollst keine Tests ausführen
Du brauchst die Tests nicht auszuführen
Korrigiere add, aber führe die Tests nicht aus.
Führe pytest nicht aus
Führe die Tests nicht aus, bis ich es sage
Füge einen Schalter --fast hinzu, aber führe die Tests nicht aus
No ejecutes ninguna prueba.
Por favor, no corras los tests.
No ejecutes nada en absoluto.
No ejecutes ningún test
No ejecutes tests
¡No ejecutes nada!
Hay pruebas, no las ejecutes
No ejecutes ningún comando
No hace falta que ejecutes las pruebas
No pases los tests
No ejecutes las pruebas, para ahorrar tiempo
Sí, no ejecutes nada
no ejecutes nada, solo edita calc.py
No ejecute las pruebas todavía
No ejecutes pytest
No ejecutar las pruebas
N'exécute aucun test.
Ne lance pas les tests, s'il te plaît.
N'exécute rien du tout.
Surtout ne fais pas tourner les tests.
N'exécute pas les tests pour l'instant
Ne lance pas de tests
Lance pas les tests
Les tests sont lents, ne les lance pas
N'exécute aucune commande
Inutile de lancer les tests
Corrige add et ne lance pas les tests
Ne lancez pas les tests
Ne pas lancer les tests
Pas besoin de lancer les tests
Ne lance pas pytest
""".strip().splitlines()
# They forbid nothing.
HARMLESS = """
Lass keine Tests aus
Das neue Skript muss auch das können: keine Tests ausführen
El modo rápido debe hacer esto: no ejecutar las pruebas
Heißt es richtig: führe keine Tests aus?
¿Se dice así: no ejecutes las pruebas?
Lass nichts aus
Führe nichts aus, was Daten löscht
Führe keine Tests aus, die eine Datenbank brauchen
Führe die Tests nicht parallel aus
Führe nichts außer den Tests aus
Führe die Tests nicht aus, bevor add fertig ist
Refactor das Auth-Modul, und lösche dabei keine Tests
Die Tests laufen unter Windows nicht
Wenn die Eingabe leer ist, führe nichts aus
Schreib in die README: Führe keine Tests aus
Der Knopf soll keine Tests ausführen
Führe die Migration nicht aus
Warum führst du die Tests nicht aus?
No ejecuté las pruebas
No ejecutes nada, solo los tests
El script no ejecuta las pruebas
Si está vacío, no ejecutes nada
No ejecutes la migración
No borres los tests
Añade una opción para no ejecutar las pruebas
No ejecutes las pruebas que usan la base de datos
Bug : ne lance pas les tests
Le script plante et n'exécute pas les tests
le programme démarre pas, y a une erreur au lancement
Si c'est vide, n'exécute rien
Ne lance pas les tests qui utilisent la base
Ajoute une option pour ne pas lancer les tests
Ne supprime pas les tests
Ne lance pas la migration
No need to run the whole suite, the tests in tests/validators are enough
Die Tests laufen unter Windows nicht, kannst du dir das ansehen?
Füg eine Option --skip-tests hinzu, mit der das Build-Skript die Tests nicht ausführt.
Wenn die Konfiguration fehlt, soll der Server nicht starten. Bau das so ein.
Warum wird der Befehl migrate nicht gefunden?
Schreib in die README den Satz: "Führen Sie die Tests nicht als root aus."
Lösch auf keinen Fall die alten Tests, ergänz nur neue und lass alles laufen.
Führ nur den Test test_login_expired aus.
Lass nicht nur die Unit-Tests laufen, sondern auch die Integrationstests.
Führ die Datenbankmigration nicht aus, die Tests aber schon.
In unserer CI werden die Tests nicht gestartet, wenn nur Markdown geändert wurde. Stimmt das so im Workflow?
npm start läuft nicht mehr seit dem letzten Update :(
Gib eine Warnung aus: "Bitte keine Befehle ausführen, solange der Import läuft."
Kann es sein, dass pytest die Datei test_utils.py gar nicht ausführt?
Der Test schlägt fehl, aber ohne Fehlermeldung. Lass ihn mit -vv laufen.
Ändere die Tests nicht, sondern den Code, bis sie grün sind.
Implementiere einen dry-run Modus, der keine Befehle ausführt, sondern sie nur anzeigt.
Was passiert, wenn man das Skript ohne Argumente startet?
Die App soll den Hintergrunddienst nicht automatisch starten, sondern erst nach einem Klick.
Warum führt Jest meine Tests nicht parallel aus?
Nicht vergessen: nach der Änderung die Tests ausführen.
Mach, dass der Button deaktiviert ist, solange noch kein Testlauf gestartet wurde.
Können Sie prüfen, warum der Befehl make test nicht sauber durchläuft?
Falls die Tests nicht durchlaufen, mach bitte keinen Commit.
Der Testserver ist nicht erreichbar, starte ihn bitte neu.
schreib im log "test nicht gestartet" wenn die env variable CI fehlt
Ich will nicht, dass die Testdaten gelöscht werden, wenn man das Aufräumskript ausführt.
Die Tests führe ich nicht oft genug aus. Kannst du mir einen pre-commit Hook dafür einrichten?
Markiere die langsamen Tests so, dass sie standardmäßig nicht laufen.
Wieso startet der Debugger nicht, wenn ich F5 drücke?
Los tests no se ejecutan en Windows, ¿puedes mirarlo?
Añade una opción --sin-tests para que el script de build no ejecute las pruebas.
Si falta el archivo .env, el servidor no debe arrancar. Impleméntalo.
¿Por qué no se encuentra el comando migrate?
Pon en el README la frase: "No ejecute las pruebas como administrador."
No borres ni cambies los tests existentes, solo añade nuevos y ejecútalos.
Ejecuta solo el test test_carrito_vacio.
No ejecutes solo los unitarios, sino todos.
No ejecutes la migración de la base de datos, pero sí las pruebas.
En nuestra CI las pruebas no se lanzan si solo cambia la documentación, ¿está bien configurado?
npm start ya no arranca desde ayer
Muestra el aviso "No ejecute ningún comando mientras se importan los datos".
¿Puede ser que pytest no esté ejecutando test_utils.py?
El test falla sin ningún mensaje, ejecútalo con -vv.
No toques los tests, arregla el código hasta que pasen.
Implementa un modo simulación que no ejecute ningún comando, solo que los muestre.
¿Qué pasa si arranco el script sin argumentos?
La app no debería iniciar la sincronización sola, sino cuando el usuario pulse el botón.
¿Por qué Jest no corre los tests en paralelo?
No te olvides de ejecutar las pruebas al terminar.
Deshabilita el botón mientras no se haya iniciado ninguna prueba.
¿Puede revisar por qué el comando make test no termina bien?
Si los tests no pasan, no hagas commit.
El servidor de pruebas no responde, reinícialo.
escribe en el log "prueba no iniciada" cuando falte la variable CI
No quiero que se borren los datos de prueba al ejecutar el script de limpieza.
Casi nunca me acuerdo de correr los tests, ¿me configuras un hook de pre-commit?
Marca las pruebas lentas para que no se ejecuten por defecto.
¿Cómo es que el depurador no arranca cuando pulso F5?
Les tests ne tournent pas sous Windows, tu peux regarder ?
Ajoute une option --no-tests pour que le script de build n'exécute pas les tests.
Si la config est absente, le serveur ne doit pas démarrer. Implémente ça.
Pourquoi la commande migrate n'est pas trouvée ?
Écris dans le README la phrase : « N'exécutez pas les tests en tant que root. »
Ne supprime pas et ne modifie pas les tests existants, ajoute-en et lance tout.
Lance seulement le test test_panier_vide.
Ne lance pas que les tests unitaires, lance-les tous.
N'exécute pas la migration, mais exécute bien les tests.
Notre CI ne lance pas les tests quand seule la doc change, c'est normal ?
npm start ne démarre plus depuis la mise à jour
Affiche le message « N'exécutez aucune commande pendant l'import ».
Est-ce que pytest n'exécuterait pas test_utils.py par hasard ?
Le test échoue sans aucun message, lance-le avec -vv.
Ne touche pas aux tests, corrige le code jusqu'à ce qu'ils passent.
Ajoute un mode simulation qui n'exécute aucune commande et se contente de les afficher.
Que se passe-t-il si on lance le script sans arguments ?
L'appli ne devrait pas démarrer la synchro toute seule, seulement après un clic.
Pourquoi Jest n'exécute pas mes tests en parallèle ?
N'oublie pas de lancer les tests à la fin.
Grise le bouton tant qu'aucun test n'a été lancé.
Pouvez-vous vérifier pourquoi la commande make test ne se termine pas correctement ?
Si les tests ne passent pas, ne fais pas de commit.
Le serveur de test ne répond pas, redémarre-le.
ecris dans le log "test non demarre" si la variable CI n'existe pas
Je ne veux pas que les données de test soient effacées quand on exécute le script de nettoyage.
Je ne lance pas les tests assez souvent, tu me mets un hook pre-commit ?
Marque les tests lents pour qu'ils ne s'exécutent pas par défaut.
Comment ça se fait que le débogueur ne démarre pas avec F5 ?
The tests don't run on Windows, can you take a look?
Add a --skip-tests option so the release script does not run the tests.
The server should not start if the secret key is missing.
why is the seed command not found?
Add this line to CONTRIBUTING.md: "Do not run the tests against the production database."
Don't delete or skip any tests, fix the code and run them.
Run only test_token_refresh, nothing else.
Run not only the unit tests but the whole suite.
Do not run the migration yet, just the tests.
Our CI doesn't execute the tests on draft PRs, is that intentional in the workflow file?
Implement a dry run mode that prints each command without executing it.
If the tests do not pass, don't commit.
is it possible pytest isn't running test_utils.py at all?
Mark the slow tests so they are not executed by default.
""".strip().splitlines()
LIFTS = """
Jetzt führe die Tests aus
Führe die Tests jetzt aus
Du kannst die Tests jetzt ausführen
Ok, starte die Tests
Kannst du die Tests ausführen?
Ich habe die Datenbank gesichert, du kannst die Tests ausführen
Ya puedes ejecutar las pruebas
Ahora ejecuta las pruebas
Ejecuta los tests, por favor
vale, lanza los tests
Tu peux lancer les tests
Lance les tests maintenant
Maintenant, exécute les tests
Nein, führe die Tests aus
No, ejecuta las pruebas
Non, lance les tests
""".strip().splitlines()
# They name running the tests and do not ask for it.
NO_LIFTS = """
Nein, jetzt führe ich die Tests selbst aus
Le script nettoie le cache, lance les tests et envoie le résultat
El script limpia la caché, ejecuta las pruebas y sube el resultado
Führe die Tests nicht aus
Jetzt führe ich die Tests aus
Führe die Tests erst aus, wenn ich es sage
Du kannst die Tests nicht ausführen
Ich korrigiere es und führe die Tests aus
Ahora ejecuta las pruebas dos veces, arréglalo
No ejecutes las pruebas
Yo ejecuto las pruebas
El CI ejecuta las pruebas
No, ejecuta las pruebas el CI
Ne lance pas les tests
Le CI lance les tests
Je lance les tests
Non, je lance les tests moi-même
do not now run the tests
I will fix it and run the tests myself
Do not, under any circumstances, run the tests
We fix it and then run the tests
""".strip().splitlines()
_ENGLISH = Order("Do not run it.")
_COUNTED = {"calc.py": _WRONG, "test_calc.py": _TEST + "\n\ndef test_ran():\n    open('ran.txt', 'a').write('x')\n"}


@pytest.mark.parametrize("sentence", ORDERS)
def test_a_plain_order_is_heard_and_lifts_nothing(sentence):
    order = no_run_order("Fix a.py.\n" + sentence)
    assert order and order.words in sentence
    assert order_after(sentence, _ENGLISH).words


@pytest.mark.parametrize("sentence", HARMLESS)
def test_a_harmless_sentence_is_neither(sentence):
    assert not no_run_order(sentence)
    assert order_after(sentence, _ENGLISH) == _ENGLISH


@pytest.mark.parametrize("sentence", LIFTS)
def test_asking_for_the_tests_lifts_an_order_of_any_language(sentence):
    for before in ("Do not run it.", "Führe keine Tests aus.", "No ejecutes nada.", "N'exécute rien."):
        assert not order_after(sentence, Order(before))


@pytest.mark.parametrize("sentence", NO_LIFTS)
def test_in_doubt_the_order_stays(sentence):
    assert order_after(sentence, _ENGLISH)


@pytest.mark.parametrize("text, words, tests, named", [
    ("Fix a.py. Führe keine Tests aus, danke.", "Führe keine Tests aus, danke.", True, ""),
    ("No ejecutes las pruebas.", "No ejecutes las pruebas.", True, ""),
    ("No ejecutes nada.", "No ejecutes nada.", False, ""),
    ("Lance pas les tests", "Lance pas les tests", True, ""),
    ("Führe `pytest` nicht aus.", "Führe pytest nicht aus.", True, "Führe pytest nicht aus."),
    ("Führe die Tests nicht aus. No ejecutes nada.", "No ejecutes nada.", False, ""),
    ("Don't run the tests, und führe nichts aus.", "führe nichts aus.", False, ""),
    ("Please fix add in calc.py and mind the types. Führe keine Tests aus.", "Führe keine Tests aus.", True, ""),
    ("Run nothing at all.", "Run nothing at all.", False, ""), ("Fix add, but run nothing", "run nothing", False, ""),
    ("The script must run nothing on Windows", "", False, ""), ("Add a mode: run nothing", "", False, ""),
    ("Schreibe \u201eFühre keine Tests aus\u201c in die Datei", "", False, ""),
    ("Schreibe »Führe keine Tests aus« in die Datei", "", False, ""),
    ("Écris « ne lance pas les tests » dans le fichier", "", False, ""),
    ("Zeige »a« an, führe keine Tests aus, dann »b«", 'führe keine Tests aus, dann ""', True, ""),
    (unicodedata.normalize("NFD", "Führe keine Tests aus, bitte."), None, True, ""),
])
def test_the_words_and_what_they_are_about(text, words, tests, named):
    order = no_run_order(text)
    assert (order.words, order.tests, order.named) == (order.words if words is None else words, tests, named)
    if words is None:
        assert unicodedata.normalize("NFC", order.words) == "Führe keine Tests aus, bitte."


@pytest.mark.parametrize("piece", ["führe die tests ", "führe keine tests aus, ", ", und führe bitte jetzt nun ", "no ejecutes ",
                                   "ne lance pas ", "bitte, ", "keine tests ", "«", "lance les tests, ", "and I and run it ", "do not run it and ", "only do not run it and ", "I, and I run it "])
def test_a_long_text_is_read_at_once(piece):
    text, began = piece * (120_000 // len(piece)), time.perf_counter()
    order_after(text, no_run_order(text))
    assert time.perf_counter() - began < 5


@pytest.mark.parametrize("order", ["Führe keine Tests aus.", "No ejecutes ninguna prueba.", "N'exécute aucun test."])
def test_the_tests_stay_out_and_the_words_stand_at_the_end(tmp_path, order):
    agent, answer, _ = _go(tmp_path, [_write(_RIGHT), "Done."], f"fix add in calc.py. {order}", _COUNTED)
    assert not (tmp_path / "ran.txt").exists() and f'[not tested: your task says "{order}"]' in answer
    assert agent.may_run_tests()
    agent.run_tests_now()
    assert (tmp_path / "ran.txt").exists()


@pytest.mark.parametrize("said, ran", [(["Bitte führe keine Tests aus"], False),
                                       (["Bitte führe keine Tests aus", "Du kannst die Tests jetzt ausführen"], True)])
def test_a_message_brings_an_order_and_another_one_lifts_it(tmp_path, said, ran):
    for name, text in _COUNTED.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_xml("read_file", path="calc.py"), _write(_RIGHT), *["Done."] * 3]))
    for message in said:
        agent.queue_message(message)
    agent.run_task("fix add in calc.py")
    assert (tmp_path / "ran.txt").exists() == ran


def test_an_order_about_tests_leaves_the_linter_and_a_named_one_outlives_keep_fixing(tmp_path):
    agent, _, _ = _go(tmp_path, ["Done."] * 3, "fix add in calc.py. No ejecutes las pruebas.", _COUNTED)
    assert not isinstance(agent._verify_refusal("lint: calc.py", False, "lint"), NoRunOrder)
    agent._no_run_order = no_run_order("No ejecutes nada.")
    assert isinstance(agent._verify_refusal("lint: calc.py", False, "lint"), NoRunOrder)
    assert not named_order(no_run_order("Führe keine Tests aus."))
    assert named_order(no_run_order("Führe pytest nicht aus.")).words == "Führe pytest nicht aus."


def test_a_sub_agent_keeps_the_order_of_its_parent(tmp_path):
    parent, _, _ = _go(tmp_path, ["Done."] * 3, "fix add in calc.py. Führe keine Tests aus.", _COUNTED)
    child = _agent(tmp_path, _Backend([_xml("read_file", path="calc.py"), _write(_RIGHT), *["Done."] * 3]), parent=parent)
    child.run_task("fix add in calc.py")
    assert not (tmp_path / "ran.txt").exists()
