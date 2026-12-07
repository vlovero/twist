#include "H5Cpp.h"
#include "argparse/argparse.hpp"
#include "cli/cli.h"
#include "cli/colors.h"
#include "fmt/base.h"
#include <exception>

int main(int argc, char **argv)
{
    try {
        set_program_args(argc, argv);
        auto args = argparse::parse<TWISTArgs>(argc, argv, true);
        if (argc == 1) {
            args.welcome();
            return 0;
        }
        else if (args.print_version) {
            return args.run();
        }
        return args.run_subcommands();
    }
    catch (const H5::Exception &e) {
        fmt::println(stderr, COLOR_RED "HDF5 Error ({}): {}" COLOR_RESET, e.getFuncName(), e.getDetailMsg());
        return 1;
    }
    catch (const std::exception &e) {
        fmt::println(stderr, COLOR_RED "Error: {}" COLOR_RESET, e.what());
        return 1;
    }
    catch (...) {
        fmt::println(stderr, COLOR_RED "Error: unknown exception occurred" COLOR_RESET);
        return 1;
    }
}
