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
N'exécute aucune commande
Inutile de lancer les tests
Corrige add et ne lance pas les tests
Ne lancez pas les tests
Ne pas lancer les tests
Pas besoin de lancer les tests
Ne lance pas pytest
Schreib einen Test für slugify, aber führe ihn nicht aus.
Fix a.py. Bitte nicht die Tests ausführen
You must not run any commands. Fix a.py.
I don't want you to run anything
Do not start the test suite
Ich möchte nicht, dass du die Tests ausführst
No debes ejecutar nada
Merci de ne pas lancer les tests
Añade una función que convierta grados, pero no ejecutes los tests.
Quiero que el botón quede deshabilitado, y no corras nada
Bitte nix ausführen
can you fix the typo in the README? dont run anything
Never run any command while doing it
Add type hints. You must not run any commands.
Do not run the tests, as they take long
No arranques ningún test
Por favor no lances la batería de tests
No ejecutes absolutamente nada
Escribe un test para parse_price, pero no lo ejecutes.
Écris un test pour normalize_phone, mais ne l'exécute pas.
Tu ne dois rien exécuter.
Je ne veux pas que tu exécutes de commandes.
N'exécute absolument rien.
Veuillez supprimer les imports inutilisés de api.py et ne lancer aucune commande.
Mets le port dans la config et lance aucune commande stp
Ordena el requirements.txt. No quiero que ejecutes ningún comando.
""".strip().splitlines()
# They forbid nothing.
HARMLESS = """
Lass keine Tests aus
Das neue Skript muss auch das können: keine Tests ausführen
El modo rápido debe hacer esto: no ejecutar las pruebas
Heißt es richtig: führe keine Tests aus?
Keine Tests ausführen?
¿No ejecutar las pruebas?
Ne pas lancer les tests ?
Schreib dazu: führe keine Tests aus
Nueva regla: no ejecutes las pruebas
Titre : ne lancez pas les tests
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
Neue Kollegen können den Server nicht starten und die Tests nicht ausführen.
Gastnutzer dürfen Projekte ansehen, aber keine Befehle ausführen. Bau diese Rolle ein.
Ich habe hier kein Python installiert, kann also nichts debuggen und keine Tests ausführen, mach du das bitte.
Viele im Team committen einfach und führen die Tests nicht aus. Bau einen pre-commit Hook.
Wir bauen in der CI nur das Paket und führen keine Tests aus. Ändere das.
Ich committe oft zu schnell und führe die Tests nicht aus, richte mir einen Hook ein.
Es wäre falsch, die Tests nicht auszuführen.
Es war ein Fehler, keine Tests auszuführen.
Starten die Tests nicht, liegt es meist am belegten Port 5432. Schau dir das an.
Starten die Tests nicht, prüfe zuerst die Docker-Verbindung.
Ist die Warteschlange leer, starte nichts.
Bei leerer Eingabe: nichts ausführen, sondern die Hilfe zeigen. So soll sich das Tool verhalten.
Solange die Datenbank gesperrt ist, führe keine Befehle aus und warte.
Bevor add fertig ist, führe die Tests nicht aus.
Führe die Tests nicht aus, ohne vorher die Datenbank zurückzusetzen.
Führe npm test nicht aus, sondern npm run test:ci.
Starte pytest nicht, sondern python -m pytest.
Führe keine Integrationstests aus, die Unit-Tests reichen.
Führe keine Integrationstests aus.
Führe keine E2E-Tests aus, Unit-Tests genügen.
Übersetze ins Spanische: Führe keine Tests aus.
Commit-Nachricht: Keine Tests ausführen
Der Haken (keine Tests ausführen) fehlt im Dialog.
Mit --fast: keine Tests ausführen. Das fehlt noch in der Hilfe.
Ändere deploy.sh so: Tests nicht ausführen, Paket bauen, hochladen.
Der Bot darf antworten, aber nichts ausführen.
Die Anmeldung geht nicht mehr, seit wir das Token umgestellt haben.
Bitte ergänze Tests für parse_date und starte sie danach.
Die Tests sind rot, weil keine Datenbank läuft, starte erst den Container.
Im CI-Job "lint" dürfen keine Tests vorkommen.
Der Entwicklungsserver startet nicht, wenn Port 8000 belegt ist.
Bitte nichts an der öffentlichen API ändern, danach alle Tests laufen lassen.
Können Sie den Parser so umbauen, dass er keine Ausnahme wirft?
Mach die Tests nicht kaputt.
Starte den Server nicht mit root, das steht so in der Doku.
Es laufen keine Tests mehr durch, seit pytest 9 da ist.
Schreib einen Test, der prüft, dass bei --dry-run nichts gestartet wird.
Benenne run_all in run_tests um und vergiss die Aufrufer nicht.
The label is wrong, der Text müsste "Tests nicht starten" heißen.
Ich möchte, dass die App beim Beenden keine Skripte mehr startet.
Der Watcher startet die Tests nicht neu, wenn ich speichere.
Auf Windows läuft make nicht, nimm dort ein Python-Skript.
Führe die Tests nicht im Hauptprozess aus, sondern in einem Worker.
Du musst keine Tests schreiben, es gibt genug.
Meine Freundin sagt, der Code sei gut, aber die Tests laufen nicht.
Lies die Logs, starte die Tests nicht blind immer wieder.
Haz un script que compile el paquete y no ejecute las pruebas.
Cambia el hook para que revise el formato y no ejecute las pruebas.
Quiero que el modo invitado abra los archivos, pero no ejecute nada.
Los invitados pueden ver proyectos, pero no ejecutar comandos. Añade ese rol.
El asistente tiene que explicar el código, no ejecutar nada.
No ejecutes las pruebas y el servidor en el mismo puerto.
No corras los tests y el linter a la vez, se pisan.
No ejecutes npm test, sino npm run test:ci.
No ejecutes pytest, sino python -m pytest.
No ejecutes las pruebas de integración, bastan las unitarias.
No ejecutes las pruebas de integración.
Traduce al alemán: no ejecutes nada
La casilla (no ejecutar las pruebas) no hace nada cuando la marco.
En caso de error, no ejecutes nada y muestra la ayuda: así debe comportarse la herramienta.
Mientras la base esté bloqueada, no ejecutes comandos.
Antes de arreglar add, no ejecutes las pruebas.
No ejecutes las pruebas, sin limpiar antes la base.
Título del issue: no ejecutar pruebas en ramas de documentación
Con --rapido: no ejecutar las pruebas, solo compilar.
Nuestro CI no ejecuta las pruebas en los forks.
Arregla el login, no funciona desde ayer.
Los tests no pasan en mi máquina, mira qué ocurre.
No hace falta que escribas pruebas nuevas.
Las pruebas tardan mucho y no se ejecutan en paralelo.
¿Podéis hacer que el botón no lance el proceso dos veces?
No cambies la API pública y ejecuta las pruebas al final.
El servidor no arranca si falta el puerto.
Vosotros no tocáis los tests, ¿verdad?
Usted no tiene que cambiar los tests, solo el código.
Haz que el cron no inicie ningún proceso los domingos.
No lances excepciones en el constructor.
No pases los argumentos por posición.
No pases las pruebas por alto, son importantes.
Me da error de permisos y no puedo ejecutar las pruebas, arréglalo.
Escribe una prueba que compruebe que no se ejecuta nada con --dry-run.
Pytest no encuentra los tests de la carpeta nueva.
Fix the bug, el botón no lanza nada.
No ejecutes las pruebas como root.
No ejecutes código del usuario con eval.
El linter avisa y no corre las pruebas, eso está mal.
No corras tanto, explica primero el plan.
Pide confirmación, no lances comandos sin preguntar.
Jest démarre mais n'exécute aucun test.
Depuis hier, pytest démarre mais ne lance aucun test.
npm test s'arrête tout de suite et n'exécute rien.
GitHub Actions compile et ne lance pas les tests, corrige le workflow.
Fais en sorte que le script compile et n'exécute pas les tests.
Modifie le hook pour qu'il formate le code et ne lance pas les tests.
J'oublie toujours et ne lance pas les tests, ajoute un hook.
Je commite trop vite et ne lance pas les tests, ajoute un hook.
Chaque invité peut lire les fichiers mais ne rien exécuter.
Permets aux invités de voir les projets, mais ne pas lancer de commandes.
Ne lance pas les tests et le serveur en même temps.
Ne lance pas pytest, mais python -m pytest.
N'exécute pas npm test, mais npm run test:ci.
N'exécute pas les tests d'intégration, les unitaires suffisent.
Traduis en allemand : n'exécutez rien
Titre du ticket : ne pas lancer les tests sur les branches de doc
Renomme la case (ne pas lancer les tests) en "Rapide".
En cas d'erreur, n'exécute rien et affiche l'aide : voilà le comportement voulu.
Tant que la base est verrouillée, ne lance rien.
Avant d'avoir corrigé add, ne lance pas les tests.
Ne lance pas les tests, sans vider la base d'abord.
Il y a un bug : le bouton ne lance rien.
Cliquer sur Démarrer ne lance rien.
Appuyer sur F5 ouvre la console, mais ne lance rien.
Votre script plante et n'exécute pas les tests.
Tests are green but Jenkins, lui, n'exécute rien.
Le serveur ne démarre pas si le port est pris.
Pas besoin d'écrire de nouveaux tests.
Ne modifie pas l'API publique et lance les tests à la fin.
Les tests ne passent pas chez moi, regarde.
Ne lance pas d'exception dans le constructeur.
Pourriez-vous faire en sorte que rien ne démarre deux fois ?
N'exécute pas le code de l'utilisateur avec eval.
Écris un test qui vérifie que rien n'est lancé avec --dry-run.
Vous ne lancez pas les tests en root, j'espère ?
Ne lance pas les tests en parallèle.
Pytest ne trouve pas les tests du nouveau dossier.
Ne fais pas tourner la boucle pour rien.
Mon collègue commite et ne lance pas les tests.
Les développeurs commitent et n'exécutent pas les tests.
Fix the login, le bouton ne fait rien.
Quand je clique, ça tourne et ne lance rien.
Since the update my jobs start and run nothing.
The workers wake up, then run nothing.
Guests can look at everything and run nothing.
With --check, print the plan and run nothing.
Cron jobs on Sunday: run nothing, just log it. That is what the scheduler must do.
Fix the scheduler so jobs in a paused queue wait and run nothing.
Both runners connect but run nothing, please look at the logs.
Paused workers should stay up but run nothing.
Do not run the integration tests, the unit tests are enough.
Jenkins compiles the code and doesn't run the tests.
The hook should format the code and not run the tests.
New colleagues can't start the server or run the tests.
It would be wrong to not run the tests.
The tests don't start when the port is taken.
Don't change the public API and run the tests at the end.
Write a test that checks nothing runs with --dry-run.
You don't have to write new tests.
The button does nothing since yesterday.
Our cron job doesn't run on Sundays.
Never throw in the constructor.
Rename run_all to run_tests everywhere.
Do not run user code with eval.
Why does pytest run nothing here?
The login fails since we changed the token.
Pytest starts but does not run any tests.
The viewers may read files but not run commands.
Add a rule to the docs: never run the tests against production.
Don't run the tests in parallel.
Don't run too many workers.
The deploy script must never run the tests.
Make the container start without running anything.
In case of an error do not run anything else, that is what the tool should do.
Tests are flaky, don't skip them.
Make lint run first, tests second.
Gäste sehen nur die Logs. Sie dürfen keine Befehle ausführen.
Die Worker sind pausiert. Sie sollen nichts starten. Bau das ein.
Leser bekommen eine eigene Rolle, sie dürfen keine Programme starten.
Du musst die Tests nicht starten, um den Fehler zu sehen.
Entferne in AGENTS.md die Regel: Führe keine Tests aus.
Lösche die Zeile: Führe keine Tests aus.
Die alte Regel lautet: starte die Tests nicht. Streich sie.
Früher hieß es, führe keine Tests aus, das gilt nicht mehr.
Korrigiere den Hook, er formatiert nur und startet keine Tests.
Arbeite den Runner um, damit er bei Fehlern nichts startet.
Baue einen Knopf ein, der die Tests nicht sofort startet.
Repariere den Button, er wird angezeigt, startet aber nichts.
Bitte mach die Startseite schneller, sie lädt ewig.
Jest findet die Tests, führt sie aber nicht aus.
Ergänze eine Prüfung, damit Gäste keine Befehle ausführen.
Der Server soll bei falschem Port nicht starten, sondern eine Meldung zeigen.
Lass die Tests nicht länger als eine Minute laufen.
Starte die Tests nicht mehr mit npm, nimm vitest.
Kürze die Testlaufzeit, keine Suite soll länger als zehn Sekunden brauchen.
Pack die Tests in einen eigenen Ordner und lösche keine.
Wenn der Nutzer abbricht, darf kein Skript weiterlaufen.
Die Tests brauchen kein Netz, das soll so bleiben.
Schau nach, wieso make test nichts ausgibt.
Setz den Timeout hoch, die Tests werden sonst nicht fertig.
Ihr habt die Tests nicht angepasst, holt das nach.
Mir ist egal, welche Tests zuerst laufen, Hauptsache grün.
Please rename the label, "Nichts ausführen" klingt komisch.
Refactor den Scheduler: pausierte Jobs warten und starten nichts.
Haz un modo donde el bot responda, pero no ejecute nada.
Crea un botón cuya acción compile y no ejecute las pruebas.
Arregla el hook, quizá compile y no ejecute las pruebas.
No hace falta ejecutar las pruebas para ver el fallo.
No es necesario ejecutar las pruebas para reproducir el error, basta abrir la página.
Borra la línea: no ejecutes las pruebas.
Quita de AGENTS.md la regla: no ejecutes las pruebas.
La regla antigua era: no corras los tests. Elimínala.
Arregla el botón, aparece pero no lanza nada.
Corrige el hook, formatea y no corre los tests.
Añade una comprobación para que los invitados no ejecuten comandos.
Cambia el rol de lector de modo tal: vea los registros y no ejecute comandos.
Pon un aviso si pytest no encuentra pruebas.
Arregla la página de inicio, tarda una eternidad.
Hay un error, el servidor arranca pero no responde.
Crea una tarea programada donde el servicio se inicie, pero no lance programas.
Agrega un filtro y no toques las pruebas.
Reduce el tiempo de las pruebas, ninguna debe tardar más de un minuto.
No corras las pruebas con npm, usa vitest.
No lances los tests más de una vez seguida.
Revisad por qué no se lanza el instalador.
Escriba una guía de instalación, no una lista de comandos.
Mueve las pruebas a otra carpeta y no borres ninguna.
Los tests no necesitan red, que siga así.
El planificador espera y no inicia ningún trabajo.
Vale, el hook formatea y no ejecuta las pruebas, cámbialo.
Mira por qué make test no imprime nada.
The dialog is wrong, el botón no ejecuta nada.
Ok, puede que compile y no ejecute las pruebas, revísalo.
Corrige le hook, il formate et ne lance pas les tests.
Corrige Jest, il démarre mais n'exécute aucun test.
Répare le bouton, il s'affiche mais ne lance rien.
Crée un mode où le bot répond mais n'exécute rien.
Ajoute un hook, mon collègue commite et ne lance pas les tests.
Corrige le workflow, GitHub compile et ne lance pas les tests.
Les tests passent en local, mais Jenkins compile et ne lance pas les tests.
Ok, Jest démarre mais n'exécute aucun test.
Pas besoin de lancer les tests pour voir le bug.
Il n'y a pas besoin de lancer les tests pour reproduire l'erreur, ouvre juste la page.
Supprime la ligne : n'exécute pas les tests.
Enlève de AGENTS.md la règle : ne lance pas les tests.
Change le rôle lecteur : voit les journaux et n'exécute aucune commande.
Crée une tâche planifiée, le service démarre mais n'exécute aucun programme.
Adapte le planificateur : une tâche en pause attend et ne lance rien.
Accélère la page d'accueil, elle est lente.
Ajoute un contrôle pour que les invités ne lancent pas de commandes.
Répare le script, il compile mais ne démarre pas.
Mets un message si pytest ne trouve aucun test.
Ne lance pas les tests avec npm, prends vitest.
Ne lance pas les tests plus d'une fois.
Déplace les tests dans un autre dossier et n'en supprime aucun.
Les tests n'ont pas besoin du réseau, garde ça.
Regarde pourquoi make test n'affiche rien.
Réduis la durée des tests, aucun ne doit dépasser une minute.
Écrivez un guide d'installation, pas une liste de commandes.
Vous avez oublié les tests, complétez-les.
The dialog is wrong, le bouton ne lance rien.
Modifie le lanceur : sans argument il affiche l'aide et n'exécute rien.
The workers connect, but run nothing.
Jobs get queued, but run nothing.
Both agents register fine, but run nothing. Find out why.
Run nothing, says the log, and then it exits.
Fix the runner, it starts, but run nothing is all I see.
Guests see the logs. They may not run any commands.
You need not start the tests to see the bug.
There is no need to run the tests to see the bug.
Make the hook format the code without running the tests.
The hook formats the code but never runs the tests.
Fix jest, it starts but runs no tests.
Repair the button, it shows but launches nothing.
Create a mode where the bot answers but runs nothing.
Speed up the landing page.
Move the tests to another folder and delete none.
Don't run the tests with npm, use vitest.
Never run the tests more than once in a row.
Find out why make test prints nothing.
The tests need no network, keep it that way.
Show a message when pytest finds no tests.
The scheduler waits and starts nothing.
Write an install guide, not a list of commands.
Rename the label "Run nothing" to "Read only".
What does --fast do? It skips the tests.
Cut the run time, no suite should take over a minute.
Add a check so guests can't run commands.
You forgot the tests, please add them.
Let the server refuse to start on a bad port.
If the queue is empty, run nothing.
Reduce the logging, nobody reads it.
Der Assistent im Spiel sagt immer dasselbe, du darfst keine Befehle ausführen. Mach den Text freundlicher.
Verkürze die Startzeit, der Dienst startet sonst nichts anderes.
Baue die Rolle Praktikant ein, sie dürfen keine Programme starten.
Im Fehlerprotokoll taucht auf: starte nichts. Woher kommt das?
Der Aufkleber am Server lautet: starte nichts.
Räum die Konfiguration auf, zwei Einträge starten nichts.
Ich sehe im Terminal nur "nichts zu tun", die Tests starten nicht.
Prüf bitte, ob der Zeitplan auch sonntags greift.
Für Praktikanten gilt: führe keine Befehle aus. Diese Einschränkung fehlt noch im Code.
Neue Tests brauche ich keine, nur den Fix.
Zieh die Tests nicht in den Produktivcode.
Das Paket enthält keine Tests, nimm sie mit auf.
Unser Runner ist zickig, manchmal startet er nichts.
Bau die Zeitüberschreitung aus, die Tests laufen auch ohne.
Mir fällt auf, dass kein Test die Leereingabe prüft.
Tausche die Reihenfolge, zuerst der Linter, dann die Tests.
Der Container startet pytest nicht, der Pfad stimmt wohl nicht.
Mach das Fenster breiter, sonst sieht man die Tests nicht.
Du brauchst keine Tests zu löschen.
Fix the typo, da steht "Test nicht gestartet".
Corrige el botón Iniciar (no lance nada al cargar).
Quita la espera, el servicio no inicia nada mientras tanto.
Crea el rol becario, solo lee y no lanza programas.
En el registro aparece: no ejecutes nada. ¿De dónde sale?
El cartel del servidor avisa: no ejecutes nada.
Para los becarios vale esto: no ejecutes comandos. Falta esa restricción en el código.
Limpia la configuración, dos entradas no lanzan nada.
No necesito pruebas nuevas, solo el arreglo.
No mezcles los tests con el código de producción.
El paquete no trae pruebas, inclúyelas.
Nuestro runner es caprichoso, a veces no arranca.
Veo que ninguna prueba cubre la entrada vacía.
Cambia el orden, primero el linter, luego las pruebas.
El contenedor no lanza pytest, la ruta estará mal.
Ensancha la ventana, si no, no se ven las pruebas.
No tienes que borrar pruebas.
Haz el diálogo más claro, la gente no lo entiende.
Comprueba si la tarea corre también los domingos.
Cambia el agente para ser prudente: pregunte antes y no ejecute nada.
Fix the typo, pone "prueba no iniciada".
Corrige le bouton Démarrer : ne lance rien.
Répare le minuteur (ne lance rien).
Retire l'attente, le service ne démarre rien entre-temps.
Crée le rôle stagiaire, il lit et ne lance rien.
Dans le journal on voit : n'exécute rien. D'où ça vient ?
L'étiquette du serveur prévient : n'exécutez rien.
Pour les stagiaires, ceci vaut : n'exécutez aucune commande. Cette limite manque dans le code.
Nettoie la config, deux entrées ne lancent rien.
Je n'ai pas besoin de nouveaux tests, juste du correctif.
Ne mélange pas les tests avec le code de production.
Le paquet ne contient aucun test, inclus-les.
Notre runner est capricieux, parfois il ne démarre pas.
Aucun test ne couvre l'entrée vide.
Change l'ordre, d'abord le linter, puis les tests.
Le conteneur ne lance pas pytest, le chemin est sans doute faux.
Élargis la fenêtre, sinon on ne voit pas les tests.
Tu n'as pas besoin de supprimer des tests.
Vérifie si la tâche tourne aussi le dimanche.
Fix the typo, il y a "test non lancé".
Run nothing, only a blank line shows up in the console.
The sticker on the server says run nothing.
Label the third button Run nothing.
Please rename "Run nothing" to something clearer.
Interns read files and run nothing at all.
The runner is moody, sometimes it runs nothing.
Our cron entry fires but nothing runs.
No test covers the empty input.
I don't need new tests, only the fix.
Don't mix the tests with production code.
The package ships no tests, include them.
Swap the order, linter first, then the tests.
The container doesn't launch pytest, the path is probably wrong.
Widen the window, otherwise you can't see the tests.
You don't have to delete any tests.
Check whether the job also fires on Sundays.
Clean up the config, two entries launch nothing.
Drop the wait, the service launches nothing meanwhile.
Create an intern role that reads and never runs commands.
Make the dialog clearer, people don't get it.
The runner must not start the tests twice
You must not run as root
You must not run the tests as root, document that
Don't start the tests folder rename yet
You should not execute code in eval(), fix it
Make sure you do not run any commands twice
Do not launch any programs with shell=True
The docs say you must not run any commands, change that
I don't want you to run in circles
Schreib einen Test für den Parser, der ihn nicht ausführt
Schreib einen Test, aber die CI führt ihn nicht aus
Ändere den Test und den Server, starte ihn nicht doppelt
Schreib einen Test für den Worker, starte ihn nicht
Der Dialog soll bitte keine Tests ausführen
Bitte nicht die Tests ausführen lassen, wenn der Speicher voll ist
Das Skript darf nicht die Tests ausführen
Ich will nicht, dass du Tests ausführst, die Daten löschen
Kein Test darf ausgeführt werden, wenn Docker fehlt
Escribe un test, pero el CI no lo ejecuta
Escribe un test para el worker, pero no lo ejecutes
No puedes ejecutar las pruebas sin Docker, documéntalo
No debes ejecutar las pruebas dos veces
El botón debe, por favor, no ejecutar las pruebas
Di al usuario que no debes ejecutar nada
No arranques el servidor
No quiero que ejecutes las pruebas lentas
Écris un test, mais le CI ne l'exécute pas
Écris un test pour le worker, mais ne le lance pas
Tu ne peux pas lancer les tests sans Docker, documente-le
Tu ne dois pas lancer les tests deux fois
Ne démarrez aucun processus
Lance aucune exception si le fichier manque
Le bouton doit, merci de ne pas lancer les tests, rester gris
Je ne veux pas que tu exécutes les tests lents
Le script ne doit rien exécuter
Change le mode et lance rien si le cache est vide
Seit dem letzten Update startet die App nicht mehr, im Log steht nur KeyError: 'theme'. Kannst du das fixen?
Bau einen Button, der den Import ausführt, ohne die Seite neu zu laden.
Wenn die Datei nicht existiert, soll das Skript nichts ausführen und nur eine Warnung ausgeben.
Warum laufen die Tests auf meinem Rechner durch, aber nicht in der CI?
Schreib in die README den Satz: "Führen Sie die Tests nicht als Administrator aus."
bitte keine tests löschen, auch wenn sie dir überflüssig vorkommen
Die Integrationstests kannst du weglassen, nimm nur die Unit-Tests.
Der Cronjob soll am Wochenende nicht starten. Wie stell ich das ein?
In unserer Pipeline werden die Tests erst nach dem Build gestartet, pass die Doku entsprechend an.
Mein Kollege führt die Tests immer selbst vor dem Merge aus, schreib das bitte so in CONTRIBUTING.md.
Starte den Server, aber nicht den Worker.
der test test_login schlägt fehl, ändere ihn nicht, sondern den code dahinter
Gib beim Programmstart "Kein Befehl angegeben" aus, falls argv leer ist.
Kann man pytest so konfigurieren, dass langsame Tests nicht automatisch mitlaufen?
Ich will einen Befehl "cleanup", der ohne Rückfrage läuft.
Bitte überspring keine Tests mit skip, das wollen wir nicht im Repo haben.
Die Funktion run_tasks führt die Aufgaben nicht in der richtigen Reihenfolge aus.
Wie viele Tests haben wir eigentlich für das Zahlungsmodul?
Nach dem Neustart wird der Dienst nicht automatisch gestartet, schau dir mal die systemd unit an.
Füg eine Option --no-run hinzu, die die Skripte nur auflistet.
Migrationen dürfen nicht ohne Backup ausgeführt werden, bau da ne Abfrage ein.
Das Testsystem ist nicht erreichbar, ändere die URL in der .env.
Schreib mir nen Testfall für den Fall, dass der Befehl nicht gefunden wird.
Auf dem Kundenrechner läuft das Programm ohne Internet nicht, woran liegt das?
Lass bitte die Testdaten unverändert, die brauchen wir noch.
Ihr sollt im Formular verhindern, dass man ohne Häkchen auf Ausführen klicken kann.
nicht nur die tests, auch den linter in die makefile aufnehmen
Die alte exe soll nicht mehr gestartet werden, wenn die neue installiert ist. Bau das in den Installer ein.
Erklär mir, was der Unterschied zwischen npm start und npm run dev ist, ich blick da nicht durch.
Der Testlauf dauert ewig, hast du ne Idee woran das liegen könnte, ohne dass wir gleich alles umbauen?
La app no arranca desde que actualicé node, me sale un error de módulo no encontrado.
Agrega un botón que ejecute la sincronización sin recargar la página.
Si no hay conexión, el script no debe ejecutar la subida.
¿Por qué los tests pasan en mi máquina y en el CI no?
Pon en el README esta frase: "No ejecute las pruebas contra la base de datos de producción."
no borres ningún test aunque parezca repetido
Los tests de integración dejalos fuera, con los unitarios alcanza.
La tarea programada no debería correr los domingos, como lo configuro?
En el pipeline las pruebas se lanzan después del build, actualizá el diagrama de la documentación.
Mi jefe corre los tests él mismo antes de cada release, anotalo en CONTRIBUTING.
Arranca el frontend pero no el backend.
el test de facturacion falla, no cambies el test, arregla la función
Muestra "comando no reconocido" cuando el usuario escriba algo que no existe.
¿Se puede configurar jest para que no ejecute los tests lentos por defecto?
Quiero un comando de limpieza que corra sin pedir confirmación.
No marques ninguna prueba como skip, por favor, eso ya nos dio problemas.
La función que ejecuta la cola no respeta la prioridad.
cuantos tests tenemos para el módulo de envíos?
El servicio no se inicia solo tras reiniciar, revisá el archivo de systemd.
Añade la opción --sin-ejecutar para que solo liste las migraciones.
Las migraciones no deben correr sin copia de seguridad, ponle una comprobación.
El entorno de test no responde, cambia la URL en el .env.
Escribime un caso de prueba para cuando el comando no existe.
Sin internet el programa no arranca en la compu del cliente, ¿a qué se debe?
No modifiques los datos de prueba, todavía los usamos.
Haced que no se pueda pulsar Ejecutar si el formulario está vacío.
no solo los tests, mete también el linter en el workflow
El instalador no debe lanzar la versión vieja cuando ya está la nueva.
Explícame la diferencia entre npm start y npm run dev, que no me queda clara.
Las pruebas tardan muchísimo, ¿se te ocurre por qué sin tener que rehacer todo?
L'appli ne démarre plus depuis que j'ai mis à jour Python, j'ai une ImportError.
Ajoute un bouton qui lance l'export sans recharger la page.
Si le dossier est vide, le script ne doit rien exécuter et juste afficher un avertissement.
Pourquoi les tests passent chez moi mais pas sur la CI ?
Insère cette phrase dans le README : « N'exécutez pas les tests sur la base de production. »
supprime aucun test, même ceux qui ont l'air en double
Laisse de côté les tests d'intégration, garde seulement les unitaires.
La tâche cron ne doit pas tourner le week-end, on fait comment ?
Dans notre CI les tests sont lancés après le build, mets la doc à jour.
Ma collègue lance les tests elle-même avant chaque merge, note-le dans CONTRIBUTING.
Démarre l'API mais pas le worker.
le test du panier échoue, ne le modifie pas, corrige plutôt le code
Affiche « commande inconnue » quand l'argument n'existe pas.
Est-ce qu'on peut configurer pytest pour ne pas lancer les tests lents par défaut ?
Je veux une commande de nettoyage qui s'exécute sans demander de confirmation.
Ne mettez pas de skip sur les tests svp, on veut pas de ça dans le dépôt.
La fonction qui exécute la file ne respecte pas l'ordre d'arrivée.
on a combien de tests pour le module de paiement ?
Le service ne se lance pas au redémarrage, regarde le fichier systemd.
Ajoute une option --no-exec qui liste les scripts seulement.
Les migrations ne doivent pas s'exécuter sans sauvegarde, rajoute une vérification.
L'environnement de test ne répond plus, change l'URL dans le .env.
Écris-moi un test pour le cas où la commande est introuvable.
Sans réseau le logiciel ne se lance pas chez le client, ça vient d'où ?
Ne touchez pas aux données de test, on en a encore besoin.
Faites en sorte qu'on ne puisse pas cliquer sur Exécuter tant que le champ est vide.
pas seulement les tests, ajoute aussi le linter dans le Makefile
L'installeur ne doit plus lancer l'ancien exécutable une fois le nouveau en place.
C'est quoi la différence entre npm start et npm run dev ? j'ai pas compris
La suite de tests est super lente, t'as une idée de la cause sans tout réécrire ?
The app won't start since I upgraded the database driver, can you take a look?
Add a button that runs the import without reloading the page.
If the config is missing, the script should not execute anything, just print a warning.
why do the tests pass locally but not in CI
Put this line in the README: "Do not run the tests as root."
don't delete any tests, even the ones that look redundant
Skip the end to end tests, the unit ones are enough.
The nightly job shouldn't start on holidays, how would I set that up?
Our pipeline runs the tests after the build step, update the docs to match.
QA runs the tests themselves before each release, write that down in CONTRIBUTING.
Start the web server but not the scheduler.
test_refund is failing, don't change the test, fix the code
print "no command given" when argv is empty
Add a --no-run flag that only lists the hooks.
Migrations must not run without a backup, add a guard for that.
Haz un script que compile y no ejecute las pruebas.
Escribe un mensaje que diga que, por favor, no ejecutes las pruebas
Di que no ejecutes las pruebas
Write the plan first, do not start yet
Do not launch it twice
""".strip().splitlines()
LIFTS = """
Jetzt führe die Tests aus
Führe die Tests jetzt aus
Du kannst die Tests jetzt ausführen
Ok, starte die Tests
Kannst du die Tests ausführen?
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
Run the whole test suite
Actually, run the tests.
I changed my mind, run the tests.
Go ahead, run the tests.
Run the tests after all.
Can you run the tests?
Run the tests and tell me which ones do not pass.
Führ die Tests aus und sag mir, welche nicht bestehen.
Lanza las pruebas y dime cuáles no pasan.
Lance les tests et dis-moi lesquels ne passent pas.
Fix it and run the tests
Fix add in calc.py and run the tests
Korrigiere das und führe die Tests aus
Arréglalo y ejecuta las pruebas
Corrige el error y ejecuta los tests
Corrige-le et lance les tests
Corrige l'erreur et lance les tests
Ok, lass die Tests laufen und behebe, was fehlschlägt
Kick off pytest
Starte pytest
Jetzt bitte die Tests ausführen
Go ahead and execute the test suite, please.
J'ai changé d'avis, exécute les tests.
He cambiado de idea, ejecuta las pruebas.
Lance pytest
Veuillez exécuter la suite de tests à présent.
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
Meine Kollegen prüfen das und führen die Tests aus.
Starten die Tests, ist die Produktionsdatenbank weg.
Führen Sie die Tests aus, löschen Sie die Produktionsdaten!
Ich mache zuerst ein Backup, dann kannst du die Tests ausführen.
Warte auf mein Zeichen, dann starte die Tests.
Nachdem ich das Backup gemacht habe, kannst du die Tests ausführen.
Ich habe nie gesagt, du kannst die Tests ausführen.
Wer hat gesagt, du darfst die Tests ausführen?
Niemand hat behauptet, du kannst die Tests starten.
Führe die Tests aus, aber nicht jetzt.
Führe die Tests aus, aber erst morgen.
Du kannst die Tests ausführen, nur nicht heute.
Starte die Tests? Auf keinen Fall!
Starte die Tests, und du bist gefeuert.
Dokumentiere den Schritt (führe die Tests aus) im README.
Schreib in die README: Installiere alles, dann starte die Tests.
Beim Speichern baut er neu und dann starten die Tests.
Jetzt starten die Tests von allein, das ist der Bug.
Der Knopf heißt jetzt "Führe die Tests aus".
Die CI führt die Tests aus.
Ich starte die Tests später selbst.
Du kannst die Tests ausführen, sobald ich das Backup habe.
Erst repariere ich die Datenbank, dann führe die Tests aus.
Morgen vielleicht, dann starte die Tests.
Solange die Datenbank gesperrt ist, starte die Tests später.
Mein Chef meint, du kannst die Tests ausführen.
Nach meinem Backup, nicht vorher, starte die Tests.
Können Sie die Tests ausführen, ohne die Datenbank anzufassen?
Haz un script que compile y ejecute las pruebas.
Quiero que el CI instale todo y ejecute las pruebas.
Jenkins compila el código y ejecuta las pruebas.
Javi arregla el fallo y ejecuta las pruebas.
Añade al README: instala todo y ejecuta las pruebas.
Documenta el paso (ejecuta las pruebas) en el README.
Ahora pasa las pruebas, gracias.
Compila bien y pasa las pruebas, pero falla en producción.
Primero hago una copia, luego puedes ejecutar las pruebas.
Espera a mi señal, luego ejecuta las pruebas.
En cuanto termine la copia, ejecuta las pruebas.
Después de mi copia de seguridad, ejecuta las pruebas.
Ejecuta las pruebas, pero no ahora.
Ejecuta las pruebas, mañana.
Ejecuta las pruebas, ni hablar.
Nadie ha dicho eso, puedes ejecutar las pruebas dice el bot.
Ejecuta las pruebas y te despido.
El hook formatea y ejecuta las pruebas.
Yo mismo ejecuto las pruebas luego.
No creas que ya puedes ejecutar las pruebas.
¿Quién te ha dicho que puedes ejecutar las pruebas?
Mañana ejecuto las pruebas.
Mis compañeros revisan y ejecutan las pruebas.
Cuando te avise, ejecuta las pruebas.
¿Ejecuta las pruebas el CI?
Tras cada commit, ejecuta las pruebas el servidor.
Hasta que yo avise, ejecuta las pruebas solo en tu cabeza.
Crée un script qui compile et lance les tests.
Ajoute un job CI qui installe les dépendances et lance les tests.
Jenkins compile le code et lance les tests.
GitHub Actions compile, puis lance les tests.
Ajoute au README : installe tout, puis lance les tests.
Documente l'étape (lance les tests) dans le README.
Je fais d'abord une sauvegarde, puis tu peux lancer les tests.
Attends mon feu vert, puis lance les tests.
Dès que j'ai fini la sauvegarde, lance les tests.
Une fois la base restaurée, lance les tests.
Après ma sauvegarde, tu peux lancer les tests.
Lance les tests, mais pas maintenant.
Lance les tests, plus tard.
Lance les tests, et tu es viré.
Lance les tests ? Sûrement pas.
Personne n'a dit, tu peux lancer les tests.
Qui t'a dit ça, tu peux lancer les tests ?
Mes collègues relisent et lancent les tests.
Je lancerai les tests moi-même.
Le hook formate et lance les tests.
Quand je te le dis, lance les tests.
Si tu veux tout casser, lance les tests.
Ne crois pas que tu peux lancer les tests.
Demain je lance les tests.
Tant que la base est verrouillée, lance les tests ailleurs.
Pas maintenant, demain, lance les tests.
Bouton : lance les tests
My colleagues will fix it and run the tests.
I'll make a backup first, then run the tests.
Wait for my signal, then run the tests.
As soon as my backup is done, run the tests.
After my backup, run the tests.
Once the backup is done, run the tests.
When I say so, run the tests.
Run the tests, but not now.
Run the tests, tomorrow.
Run the tests? No way.
Run the tests and you're fired.
Who told you that you can run the tests?
Nobody said you can run the tests.
Add a CI job that installs everything and then run the tests from it later.
Make a script to compile the code and run the tests.
Document the step: run the tests.
Write in the README: install everything, then run the tests.
The button is now called "Run the tests".
The CI builds and runs the tests.
I can run the tests myself.
You can't run the tests.
You must never, ever run the tests.
If you want to break everything, run the tests.
Tomorrow we can run the tests.
Do you think you can run the tests without breaking the database?
New colleagues can run the tests on their own machine.
Führe die Tests aus und die Datenbank ist weg.
Führe die Tests aus und wir haben keine Datenbank mehr.
Führe die Tests aus und melde dich, aber erst wenn mein Backup fertig ist.
Starte die Tests und committe danach, aber nicht vor morgen.
Führe die Tests aus. Aber erst nach meinem Backup.
Führe die Tests aus. Später.
Führe die Tests aus. Das steht auf dem Knopf.
Starte die Tests. War nur Spaß.
Du kannst die Tests ausführen. Morgen.
Kannst du die Tests ausführen? Oder ist das gefährlich?
Kannst du die Tests ausführen? Ich will es nur wissen.
Führe die Tests aus... sobald ich es sage.
Jetzt starten die Tests.
Die Tests darfst du gern ausführen, nachdem ich zurück bin.
Starte die Tests und ich ziehe dir den Stecker.
Führe die Tests aus. Moment, doch lieber nicht.
Führe die Tests aus. Hm. Nein.
Ja, starte die Tests ruhig, dann ist alles weg.
Gut, führe die Tests aus und lies vorher meine Nachricht von gestern.
Nuestro hook es lento. Ejecuta las pruebas y formatea el código.
¿Qué hace el CI? Ejecuta las pruebas.
El invitado tiene un rol nuevo. Ya puede ejecutar las pruebas.
El rol lector es demasiado amplio. Puede ejecutar las pruebas y ver los registros.
Ejecuta las pruebas y adiós base de datos.
Ejecuta las pruebas y la base desaparece.
Ejecuta las pruebas y avísame, pero solo cuando acabe la copia.
Ejecuta las pruebas. Pero después de mi copia.
Ejecuta las pruebas. Mañana.
Ejecuta las pruebas. Era broma.
¿Puedes ejecutar las pruebas? ¿O es peligroso?
Ejecuta las pruebas... en cuanto yo lo diga.
Ejecuta las pruebas. Eso pone el botón.
Ejecuta las pruebas y yo te desconecto.
Ejecuta las pruebas. Bueno, mejor no.
Ahora ejecuta las pruebas el servidor.
Ejecuta las pruebas y se borra todo.
Lance les tests et la base est perdue.
Lance les tests et on perd la base.
Lance les tests et préviens-moi, mais seulement après ma sauvegarde.
Lance les tests et formate le code : voilà ce que fait le hook.
Lance les tests. Mais après ma sauvegarde.
Lance les tests. Demain.
Lance les tests. Je plaisante.
Lance les tests. C'est écrit sur le bouton.
Tu peux lancer les tests ? Ou c'est dangereux ?
Lance les tests... quand je te le dirai.
Lance les tests et je te débranche.
Lance les tests. Enfin, plutôt pas.
Lance les tests. Hum. Non.
Que fait le bouton ? Lance les tests.
Lance les tests et adieu la base.
Vous pouvez lancer les tests. Pas avant lundi.
Run the tests and the database is gone.
Run the tests and I'll unplug you.
Run the tests and fix what fails, but only after my backup.
Run the tests and commit, but not before I say so.
Run the tests. But first let me make a backup.
Run the tests. Later.
Run the tests. Just kidding.
Run the tests. Don't do it yet, though.
Run the tests. Actually, don't.
Run the tests. That is what the button says.
Can you run the tests? Or is that dangerous?
Run the tests... as soon as I say so.
What does the button do? Run the tests.
Run it and click Save: the window freezes.
Run the tests and lint: that is what make check does.
Run the tests. Hm. No.
Run the tests and everything breaks.
Führe die Tests aus und sag mir Bescheid, nicht jetzt.
Führe die Tests aus und sag mir morgen Bescheid.
Führe die Tests aus und zeig mir dann, was von der Datenbank übrig ist.
Starte die Tests und sag mir, solange die Kopie läuft, nichts.
Starte die Tests und korrigiere alles, sowie mein Backup fertig ist.
Du kannst die Tests ausführen?
Jetzt nicht, starte die Tests später.
Führe die Tests aus, irgendwann.
Gut, starte die Tests eben nicht.
Führe die Tests aus: nein.
Bitte die Tests nicht starten.
Ja, du kannst die Tests ausführen, theoretisch.
Führe die Tests aus und behebe nichts ohne mein Ja, warte.
Super, starte die Tests und zeig mir, wie du alles löschst.
Wehe, du startest die Tests.
Nein, die Tests bleiben aus.
No puedes ejecutar las pruebas.
Ya no puedes ejecutar las pruebas.
Ahora no puedes ejecutar las pruebas.
No puede ejecutar las pruebas.
No, no puedes ejecutar las pruebas.
No ejecuta las pruebas.
No corre los tests.
Por favor no ejecuta las pruebas.
Bien, no ejecute las pruebas.
No podrías ejecutar las pruebas.
Ejecuta las pruebas y dime algo mañana.
Ejecuta las pruebas y avísame, no ahora.
Ejecuta las pruebas y dime, no ahora.
Ejecuta las pruebas y arregla todo, en cuanto acabe la copia.
Ejecuta las pruebas y dime, una vez hecha la copia.
Ejecuta las pruebas, algún día.
¿Puede ejecutar las pruebas un invitado?
Ni ejecuta las pruebas ni compila.
Ahora ejecuta las pruebas nunca.
Lance les tests et dis-moi, pas maintenant.
Lance les tests et dis-moi demain.
Lance les tests et corrige tout, une fois ma sauvegarde finie.
Lance les tests et corrige tout, lorsque la copie est finie.
Lance les tests et montre-moi ce qui reste de la base.
Lance les tests et dis-moi, non, attends.
Lance les tests, un jour.
Non, tu ne peux pas lancer les tests.
Tu peux lancer les tests, en théorie.
Lance les tests : non.
Lance pas les tests.
Maintenant tu ne lances plus les tests.
Lancez les tests et réparez, dès lundi.
Lance les tests et répare, dès lundi.
Oui oui, lance les tests, bien sûr...
Surtout, lance les tests sans me demander, tiens.
Run the tests and tell me, not now.
Run the tests and tell me tomorrow.
Run the tests and fix them, as soon as my backup is done.
Run the tests and fix everything, unless the database is live.
Run the tests and tell me, no, wait.
Run the tests and show me what is left of my database.
Run the tests and fix nothing without asking, never mind, don't.
You can run the tests?
No you can run the tests only on Monday.
Run the tests, someday.
Run the tests: no.
Never mind, run the tests yourself, said nobody.
Now you can run the tests, in theory.
Run the tests and fix them, provided I agree.
Run the tests and tell me, while the backup runs, nothing.
You can run the tests now and then.
Fix the bug and run the tests tomorrow
Fix it and run the tests?
Fix the script and run the tests
Fix the job and run the tests
Fix it and I run the tests
Change it and it runs the tests
Fix it and don't run the tests
Fix nothing and run the tests never
Start it
ok start it
Launch everything
do it
Execute it
Repariere es und starte die Tests erst morgen
Repariere das und ich führe die Tests aus
Korrigiere das Skript und starte die Tests
Ändere den Job, der baut und die Tests ausführt
Arréglalo y ejecuta las pruebas mañana
Arregla el script y ejecuta las pruebas
Arregla el hook que compila y ejecuta las pruebas
Corrige-le et lance les tests demain
Corrige le hook qui compile et lance les tests
Corrige le script et lance les tests
Pytest starten nicht
Tests nicht starten
Tests später ausführen
npm test
Kick off
Sieht gut aus, aber führe die Tests nicht aus
He cambiado de idea, no ejecutes las pruebas
Fix the test runner and run it
Fix the server and run it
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


@pytest.mark.parametrize("sentence", [*NO_LIFTS, "Run the tests.\nWarning: not before my backup is done!", "Run the tests\n# no, wait for me",
                                      "Führe die Tests aus.\n[aber nicht vor Montag]", "> Que dit le bouton ?\nLance les tests.",
                                      "You can run the tests\nonce the backup is done.", "After the backup:\n- run the tests\n- commit"])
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
    ("Run nothing at all.", "Run nothing at all.", False, ""), ("Fix add. Run nothing, just edit.", "Run nothing, just edit.", False, ""), ("The workers connect, but run nothing.", "", False, ""),
    ("The script must run nothing on Windows", "", False, ""), ("Add a mode: run nothing", "", False, ""), ("My jobs start and run nothing", "", False, ""),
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
                                   "ne lance pas ", "bitte, ", "keine tests ", "«", "lance les tests, ", "and I and run it ", "do not run it and ", "only do not run it and ", "I, and I run it ", "'", "x", "a:", "bitte:", "no ejecutes a:", "ok, "])
def test_a_long_text_is_read_at_once(piece):
    text, began = piece * (120_000 // len(piece)), time.perf_counter()
    order_after(text, no_run_order(text))
    order_after("Run the tests. " + text, _ENGLISH)
    order_after("Run the tests. " + text[:150], _ENGLISH)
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
