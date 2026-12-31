# SPDX-License-Identifier: AGPL-3.0-or-later
# Starts a program of a gem with the packages of the Gemfile: ruby bundled.rb GEM PROGRAM [arguments]
require "bundler/setup"
gem_name, program = ARGV.shift(2)
$PROGRAM_NAME = program
load Gem.bin_path(gem_name, program)
