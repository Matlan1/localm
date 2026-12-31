# SPDX-License-Identifier: AGPL-3.0-or-later
# Runs the test file, or every test file below the folder, that is the first argument, with the code in test and lib at hand.
target = ARGV.shift
$LOAD_PATH.unshift(File.expand_path("test"), File.expand_path("lib"))
if File.directory?(target)
  Dir.glob("**/{test_*,*_test}.rb", base: target).sort.each { |file| require File.expand_path(file, target) }
else
  $PROGRAM_NAME = File.expand_path(target)
  load $PROGRAM_NAME
end
