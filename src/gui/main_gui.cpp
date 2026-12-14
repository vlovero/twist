#include "H5Cpp.h"
#include "fmt/base.h"
#include "gui/gui_app.h"
#include "shared.h"
#include <exception>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
    try {
        set_program_args(argc, argv);
        std::vector<std::string> initial_files;
        for (int i = 1; i < argc; i++) {
            initial_files.emplace_back(argv[i]);
        }

        TWIST::Gui::GuiApp app;
        if (!app.init(initial_files)) {
            return 1;
        }
        return app.run();
    }
    catch (const H5::Exception &e) {
        fmt::println(stderr, "HDF5 Error ({}): {}", e.getFuncName(), e.getDetailMsg());
        return 1;
    }
    catch (const std::exception &e) {
        fmt::println(stderr, "Error: {}", e.what());
        return 1;
    }
    catch (...) {
        fmt::println(stderr, "Error: unknown exception occurred");
        return 1;
    }
}
